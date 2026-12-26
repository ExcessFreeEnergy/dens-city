"""Consolidated unit and GPU tests for TinyCDFT FMT/WCA kernels and Generalized Born solvation."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from tinygrad import Tensor, dtypes

from dens_city.boltzmann.hydration import ensure_egnn_checkpoint_and_data
from dens_city.cdft import BatchedTinyCDFT, GeneralizedBornSolvation, KernelBuilder, TinyCDFT
from dens_city.cdft.cdft import get_or_create_batched_cdft
from dens_city.utils.materials import MolecularBatch
from dens_city.utils.mol2 import MaterialLoader
from dens_city.utils.thermo import compute_wca_dispersion_integral


def test_fmt_wca_integrals_wall_steric_exclusion_and_dispersion_scaling() -> None:
    """Analytical FMT/WCA kernel integrals, clamped dV/dz=0 steric exclusion walls, and London dispersion scaling."""
    sigma, epsilon_k, dz = 3.405, 119.8, 0.05
    r = sigma / 2.0
    fmt = KernelBuilder.build_fmt_planar_kernels_np(sigma, dz)
    assert math.isclose(float(fmt["w3"].sum() * dz), (4.0 / 3.0) * math.pi * (r**3), rel_tol=1e-3)
    assert math.isclose(float(fmt["w2"].sum() * dz), 4.0 * math.pi * (r**2), rel_tol=1e-3)
    assert math.isclose(float(fmt["w1"].sum() * dz), r, rel_tol=1e-3)
    assert math.isclose(float(fmt["w0"].sum() * dz), 1.0, rel_tol=1e-3)

    att, _ = KernelBuilder.build_wca_attraction_kernel_np(sigma, epsilon_k, dz)
    assert math.isclose(float(att.sum()) * dz, compute_wca_dispersion_integral(sigma, epsilon_k), rel_tol=1e-3)

    ensure_egnn_checkpoint_and_data()
    colloid = MaterialLoader.load_material("colloidal_hard_sphere")
    wall_sigma = 3.4
    steric_r = 0.5 * (0.5 * (wall_sigma + colloid.effective_sigma))
    v_ext, dv_ext = KernelBuilder.build_slit_wall_np(
        n_grid=128, dz=0.5, fluid_sigma=colloid.effective_sigma, wall_sigma=wall_sigma
    )
    z_coords = np.linspace(0.25, 128 * 0.5 - 0.25, 128)
    assert np.all(v_ext[(z_coords <= steric_r) | (z_coords >= (64.0 - steric_r))] >= 1e5)
    assert np.all(dv_ext[v_ext >= 1e6] == 0.0)

    assert math.isclose(MaterialLoader.load_material("argon").effective_epsilon_k, 119.8, rel_tol=1e-2)
    # Surface-intensive effective LJ well depth eliminates the old O(N) dispersion explosion (400-1200 K)
    eps_5cb = MaterialLoader.load_material("5cb").effective_epsilon_k
    assert 20.0 <= eps_5cb <= 200.0


@pytest.mark.gpu
def test_tiny_cdft_autograd_b1_parity_virial_and_bulk_consistency() -> None:
    """TinyCDFT autograd, B=1 batched parity, Rosenfeld bulk mu_ex gradient ~0, and virial pressure scaling."""
    argon = MaterialLoader.load_material("argon")
    solver = TinyCDFT(argon, n_grid=96, learning_rate=0.02)
    init_rho = solver.get_density_profile().copy()
    v_ext = solver.v_ext.numpy().flatten()
    assert np.all(init_rho[v_ext >= 50.0] < 1e-15) and np.all(init_rho[v_ext < 50.0] > 0.0)
    solver.grand_potential().backward()
    grad = solver.psi.grad.numpy()
    assert np.all(np.isfinite(grad)) and not np.all(grad == 0.0)
    res = solver.solve(steps=50, verbose=False)
    assert np.all(res["rho"][v_ext >= 50.0] < 1e-12) and np.isfinite(res["wall_pressure_bar"])

    single = TinyCDFT(argon, n_grid=64, learning_rate=0.02)
    batched = BatchedTinyCDFT(
        batch=MolecularBatch.create_batch([argon], batch_size=1, target_n_particles=16), n_grid=64, learning_rate=0.02
    )
    res_s, l_b = single.solve(steps=25, verbose=False), batched.solve(steps=25, verbose=False)
    np.testing.assert_allclose(res_s["loss_history"], l_b, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(res_s["rho"], batched.get_density_profiles()[0], rtol=1e-4, atol=1e-6)
    assert math.isclose(res_s["wall_pressure_bar"], batched.get_wall_contact_pressures()[0], rel_tol=1e-4)

    mat_bulk = MaterialLoader.load_material("argon", temperature_k=300.0, bulk_density_a3=0.005)
    cdft_bulk = TinyCDFT(material=mat_bulk, n_grid=128, slit_width_a=40.0, temperature_k=300.0, bulk_density_a3=0.005)
    cdft_bulk.v_ext = Tensor.zeros(1, 1, cdft_bulk.n_grid, 1, dtype=dtypes.float32).realize()
    cdft_bulk.psi = Tensor.zeros(1, 1, cdft_bulk.n_grid, 1, dtype=dtypes.float32).realize()
    cdft_bulk.psi.requires_grad = True
    cdft_bulk.grand_potential().backward()
    assert float(np.max(np.abs(cdft_bulk.psi.grad.numpy()[0, 0, 20:-20, 0]))) < 1e-2
    cdft_bulk.psi.grad = None

    cdft_v = TinyCDFT(material=mat_bulk, n_grid=128, slit_width_a=40.0, temperature_k=300.0, bulk_density_a3=0.005)
    cdft_v.solve(steps=200, verbose=False)
    p1 = cdft_v.get_wall_contact_pressure()
    cdft_v.psi = (cdft_v.psi.detach() + math.log(2.0)).realize()
    assert abs(cdft_v.get_wall_contact_pressure() - 2.0 * p1) / max(p1, 1e-6) < 1e-3


@pytest.mark.gpu
def test_batched_cdft_reset_precomputed_guards_and_execution() -> None:
    """BatchedTinyCDFT zeroes dummy masks, ignores mismatched precomputed data, and rejects invalid reset atomically."""
    argon = MaterialLoader.load_material("argon")
    dz_128 = max(40.0, 12.0 * argon.effective_sigma) / 128
    fmt = KernelBuilder.build_fmt_planar_kernels_np(argon.effective_sigma, dz_128)
    att, _ = KernelBuilder.build_wca_attraction_kernel_np(argon.effective_sigma, argon.effective_epsilon_k, dz_128)
    argon.precomputed_cdft_data = {
        "fmt_w3": fmt["w3"],
        "fmt_w2": fmt["w2"],
        "fmt_w1": fmt["w1"],
        "fmt_w0": fmt["w0"],
        "fmt_wv2": fmt["wv2"],
        "fmt_wv1": fmt["wv1"],
        "att_arr": att,
        "v_ext_np": np.zeros(128, dtype=np.float32),
        "slit_w": 128 * dz_128,
        "dz": dz_128,
    }
    assert TinyCDFT(argon, n_grid=64, learning_rate=0.02).solve(steps=5, verbose=False)["rho"][0] < 1e-12
    assert (
        TinyCDFT(argon, n_grid=128, wall_sigma=4.0, learning_rate=0.02).solve(steps=5, verbose=False)["rho"][0] < 1e-12
    )

    argon_clean = MaterialLoader.load_material("argon")
    batch1 = MolecularBatch.create_batch([argon_clean], batch_size=2, target_n_particles=16)
    solver = BatchedTinyCDFT(batch=batch1, n_grid=64, learning_rate=0.02)
    orig_slit = list(solver.slit_widths)
    with pytest.raises(ValueError, match="batch_size"):
        solver.reset_batch(MolecularBatch.create_batch([argon_clean], batch_size=4, target_n_particles=16))

    overflow = SimpleNamespace(
        batch_size=2,
        materials=[],
        molecule_mask=Tensor([1.0, 0.0], dtype=dtypes.float32),
        conditioning=Tensor([[3.405, 119.8, 300.0, 0.005, -8.0], [0.0, 0.0, 300.0, 0.0, 0.0]], dtype=dtypes.float32),
        temperature_k=Tensor([300.0, 300.0], dtype=dtypes.float32),
        bulk_density_a3=Tensor([0.005, 0.0], dtype=dtypes.float32),
        slit_width_a=Tensor([2.0, 40.0], dtype=dtypes.float32),
    )
    with pytest.raises(ValueError, match="max_fmt_k"):
        solver.reset_batch(overflow)  # type: ignore[arg-type]
    assert solver.slit_widths == orig_slit
    c1 = get_or_create_batched_cdft(batch1, batch_size=2, n_grid=64, learning_rate=0.02)
    c2 = get_or_create_batched_cdft(overflow, batch_size=2, n_grid=64, learning_rate=0.02)  # type: ignore[arg-type]
    assert c2 is not c1 and c2.max_fmt_k > c1.max_fmt_k

    batch32 = MolecularBatch.create_batch(
        [argon_clean, MaterialLoader.load_material("water"), MaterialLoader.load_material("benzene")],
        batch_size=32,
        target_n_particles=128,
    )
    bcdft = BatchedTinyCDFT(batch=batch32, n_grid=128, learning_rate=0.02)
    losses = bcdft.solve(steps=30, verbose=False)
    assert losses[-1] < losses[0] and np.all(np.array(bcdft.get_wall_contact_pressures()[3:]) == 0.0)


@pytest.mark.gpu
def test_generalized_born_descreening_dielectric_charge_scaling_and_no_aliasing() -> None:
    """GeneralizedBornSolvation volume descreening, dielectric scaling (up to 191.3), q^2 scaling, and no lazy buffer aliasing."""
    gb_unspec = GeneralizedBornSolvation()
    x_ion = Tensor([[[0.0, 0.0, 0.0]]], dtype=dtypes.float32)
    q_ion = Tensor([[1.0]], dtype=dtypes.float32)
    z_ion = Tensor([[11.0]], dtype=dtypes.float32)
    m_ion = Tensor.ones(1, 1, 1, dtype=dtypes.float32)

    with pytest.raises(ValueError, match="Solvent dielectric constant must be explicitly provided"):
        gb_unspec.compute_solvation_free_energy(x_ion, q_ion, z_ion, m_ion)
    e_vac = gb_unspec.compute_solvation_free_energy(x_ion, q_ion, z_ion, m_ion, dielectric_constant=1.0)
    e_wat = gb_unspec.compute_solvation_free_energy(x_ion, q_ion, z_ion, m_ion, dielectric_constant=78.4)
    assert abs(float(e_vac.numpy()[0])) < 1e-5 and float(e_wat.numpy()[0]) < -50.0
    assert gb_unspec.compute_solvation_free_energy(x_ion, q_ion, z_ion, m_ion, dielectric_constant=90.0).item() < float(
        e_wat.numpy()[0]
    )

    with pytest.raises(ValueError, match="dielectric_constant"):
        gb_unspec.compute_solvation_free_energy(x_ion, q_ion, z_ion, m_ion, dielectric_constant=0.0)
    with pytest.raises(ValueError, match="solute_dielectric"):
        GeneralizedBornSolvation(solute_dielectric=0.0)

    # Volume descreening on water molecule
    gb_wat = GeneralizedBornSolvation(dielectric_constant=78.4)
    alpha = gb_wat.compute_born_radii(
        Tensor([[[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]], dtype=dtypes.float32),
        Tensor([[8, 1, 1]], dtype=dtypes.float32),
        Tensor.ones(1, 3, 1, dtype=dtypes.float32),
    ).numpy()[0, :, 0]
    assert alpha[0] >= 1.43 and alpha[1] >= 1.11 and not np.isnan(alpha).any()

    # Quadratic charge scaling & high-dielectric stability
    dg_q = gb_wat.compute_solvation_free_energy(
        Tensor([[[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]], dtype=dtypes.float32),
        Tensor([[1.0], [2.0]], dtype=dtypes.float32),
        Tensor([[11], [11]], dtype=dtypes.float32),
        Tensor.ones(2, 1, 1, dtype=dtypes.float32),
    ).numpy()
    np.testing.assert_allclose(dg_q[1] / dg_q[0], 4.0, rtol=1e-3)

    for eps in (2.0, 10.0, 78.4, 191.3):
        born = gb_unspec.compute_solvation_free_energy(
            Tensor([[[0.0, 0.0, 0.0], [1.40, 0.0, 0.0], [0.0, 1.40, 0.0]]]),
            Tensor([[-0.2, 0.4, -0.2]]),
            Tensor([[6.0, 8.0, 7.0]]),
            Tensor([[[1.0], [1.0], [1.0]]]),
            dielectric_constant=eps,
        ).numpy()[0]
        assert np.isfinite(born) and -30.0 < born < 0.0
