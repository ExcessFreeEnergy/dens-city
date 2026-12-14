"""Consolidated GPU tests for Boltzmann priors, Z-matrix/RealNVP/Composite bijectors, torsions, energy, generator, and MCMC."""

from __future__ import annotations

import math

import numpy as np
import pytest
from tinygrad import Tensor, dtypes, nn

pytestmark = pytest.mark.gpu

from dens_city.boltzmann.bijectors import (
    AffineCouplingLayer,
    Base2CartesianFlow,
    BaseFlow,
    CompositeFlow,
    NormalizingFlow,
    RealNVPFlow,
    ZMatrixBijector,
    compute_cartesian_torsion_loss,
    compute_torsion_rotamer_loss,
)
from dens_city.boltzmann.energy import MicroscopicEnergy, regularize_energy
from dens_city.boltzmann.generator import BoltzmannGenerator
from dens_city.boltzmann.prior import CDFTBaseDistribution
from dens_city.cdft import TinyCDFT
from dens_city.utils.materials import MolecularBatch
from dens_city.utils.mol2 import MaterialLoader


def test_cdft_prior_sampling_uniformity_and_log_prob() -> None:
    """CDFTBaseDistribution inverse-CDF histogram matches cDFT profile, XY is uniform, and log_prob matches theory."""
    argon = MaterialLoader.load_material("argon")
    n_grid, slit_w = 128, 20.0
    cdft = TinyCDFT(argon, n_grid=n_grid, slit_width_a=slit_w)
    rho_np = cdft.solve(steps=50, verbose=False)["rho"]
    prior = CDFTBaseDistribution(rho_z=rho_np, l_z=slit_w, box_size_xy=(30.0, 30.0), n_particles=1)
    n_samples = 100_000
    z_coords = prior.sample(n_samples=n_samples)[..., 2].numpy().flatten()
    counts, _ = np.histogram(z_coords, bins=np.linspace(0.0, slit_w, n_grid + 1))
    rho_samp = (counts / (n_samples * cdft.dz_val)) * prior.total_mass
    r2 = 1.0 - float(np.sum((rho_np - rho_samp) ** 2)) / float(np.sum((rho_np - np.mean(rho_np)) ** 2))
    assert r2 > 0.98

    p_xy = CDFTBaseDistribution(rho_z=np.ones(64, dtype=np.float64), l_z=15.0, box_size_xy=(25.0, 35.0), n_particles=1)
    s_xy = p_xy.sample(n_samples=25_000).numpy()
    assert math.isclose(float(np.mean(s_xy[..., 0])), 12.5, rel_tol=0.05) and math.isclose(
        float(np.mean(s_xy[..., 1])), 17.5, rel_tol=0.05
    )

    z_c = np.linspace(0.1, 19.9, 100)
    rho_s = np.sin(z_c * (math.pi / 20.0)) + 0.2
    p2 = CDFTBaseDistribution(rho_z=rho_s, l_z=20.0, box_size_xy=(30.0, 30.0), n_particles=2)
    lp = p2.log_prob(Tensor([[[10.0, 10.0, 5.0], [20.0, 20.0, 15.0]]])).item()
    tot_m = float(np.sum(rho_s * (20.0 / 100)))
    exact_lp = (
        -2.0 * math.log(900.0 * tot_m)
        + math.log(float(np.interp(5.0, z_c, rho_s)))
        + math.log(float(np.interp(15.0, z_c, rho_s)))
    )
    assert math.isclose(lp, exact_lp, rel_tol=1e-3)


@pytest.mark.parametrize("n_atoms", [3, 6, 10])
def test_zmatrix_roundtrip_analytical_and_fd_jacobian(n_atoms: int) -> None:
    """ZMatrixBijector roundtrips IC->Cartesian->IC, preserves rigid volume, and matches finite-diff log|det J|."""
    rng = np.random.default_rng(42 + n_atoms)
    bij = ZMatrixBijector(n_atoms=n_atoms)
    bonds_np = rng.uniform(1.2, 1.8, size=n_atoms - 1).astype(np.float32)
    angles_np = rng.uniform(0.8, 2.3, size=n_atoms - 2).astype(np.float32)
    tors_np = rng.uniform(-math.pi + 0.1, math.pi - 0.1, size=n_atoms - 3).astype(np.float32) if n_atoms >= 4 else None
    coords, ld_fwd = bij.forward(
        bonds=Tensor(bonds_np), angles=Tensor(angles_np), torsions=Tensor(tors_np) if tors_np is not None else None
    )
    ic_rec, ld_inv = bij.inverse(coords)
    assert np.max(np.abs(bonds_np - ic_rec["bonds"].numpy())) < 1e-5
    assert np.max(np.abs(angles_np - ic_rec["angles"].numpy())) < 1e-5
    if tors_np is not None:
        assert np.max(np.abs(tors_np - ic_rec["torsions"].numpy())) < 1e-5
    assert math.isclose(ld_fwd.item() + ld_inv.item(), 0.0, abs_tol=1e-5)

    if n_atoms == 6:
        b5, a5 = Tensor([1.54, 1.52, 1.53, 1.55]), Tensor([1.91, 1.95, 1.88])
        bij5 = ZMatrixBijector(n_atoms=5)
        t_vals = np.array([1.04, -0.78], dtype=np.float32)
        _, ld_ana = bij5.forward(bonds=b5, angles=a5, torsions=Tensor(t_vals))
        exact_ld = math.log(1.52) + sum(
            math.log((b5.numpy()[i - 1] ** 2) * math.sin(a5.numpy()[i - 2])) for i in range(3, 5)
        )
        assert math.isclose(ld_ana.item(), exact_ld, rel_tol=1e-4)
        _, ld_rot = bij5.forward(bonds=b5, angles=a5, torsions=Tensor([-2.5, 0.9]))
        assert math.isclose(ld_ana.item(), ld_rot.item(), abs_tol=1e-6)

        ic_vec = np.concatenate([b5.numpy(), a5.numpy(), t_vals]).astype(np.float64)
        eps = 1e-4

        def _free(ic: np.ndarray) -> np.ndarray:
            c = bij5.forward(internal_coords=Tensor(ic.astype(np.float32)))[0].numpy().astype(np.float64)
            return np.concatenate([[c[1, 0], c[2, 0], c[2, 1]], c[3:].reshape(-1)])

        jac = np.column_stack(
            [
                (_free(ic_vec + np.eye(len(ic_vec))[j] * eps) - _free(ic_vec - np.eye(len(ic_vec))[j] * eps))
                / (2.0 * eps)
                for j in range(len(ic_vec))
            ]
        )
        assert math.isclose(ld_ana.item(), float(np.linalg.slogdet(jac)[1]), abs_tol=1e-2)


def test_realnvp_composite_flows_and_torsion_dihedral_biasing() -> None:
    """Affine/RealNVP/Composite flows invert and backprop; dihedral extraction and collinear torsion autograd are finite."""
    layer = AffineCouplingLayer(dim=8, hidden_dim=32, swap=True)
    x_a = Tensor.randn(4, 8)
    y_a, ld_af = layer.forward(x_a)
    xr_a, ld_ai = layer.inverse(y_a)
    assert (x_a - xr_a).abs().max().item() < 1e-5 and (ld_af + ld_ai).abs().max().item() < 1e-5

    nvp = RealNVPFlow(dim=6, n_layers=2, hidden_dim=16)
    x_n = Tensor.randn(4, 6)
    y_n, ld_nf = nvp.forward(x_n)
    xr_n, ld_ni = nvp.inverse(y_n)
    assert (x_n - xr_n).abs().max().item() < 1e-5 and (ld_nf + ld_ni).abs().max().item() < 1e-5
    loss_n = (0.5 * (y_n * y_n).sum(axis=-1) - ld_nf).mean()
    loss_n.backward()
    for p in nn.state.get_parameters(nvp):
        assert p.grad is not None and np.all(np.isfinite(p.grad.numpy()))
        p.grad = None

    comp = CompositeFlow(n_atoms=5, n_layers=2, hidden_dim=16)
    c_orig, _ = comp.zmat.forward(
        bonds=Tensor.ones(4, 4) * 1.5, angles=Tensor.ones(4, 3) * 1.8, torsions=Tensor.ones(4, 2) * 0.5
    )
    z_c, ld_ci = comp.inverse(c_orig)
    c_rec, ld_cf = comp.forward(z_c)
    assert (c_orig - c_rec).abs().max().item() < 1e-4 and (ld_ci + ld_cf).abs().max().item() < 1e-4

    # Rotamer loss minima/barriers + collinear torsion gradient finiteness
    assert math.isclose(
        compute_torsion_rotamer_loss(Tensor([math.pi, -math.pi / 3.0]), periodicity=3).item(), 0.0, abs_tol=1e-5
    )
    assert math.isclose(
        compute_torsion_rotamer_loss(Tensor([0.0, 2.0 * math.pi / 3.0]), periodicity=3).item(), 2.0, abs_tol=1e-5
    )
    pos_col = Tensor(np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 1.0, 0.0]], dtype=np.float32))
    pos_col.requires_grad = True
    compute_cartesian_torsion_loss(pos_col, Tensor([[0, 1, 2, 3]])).backward()
    assert np.all(np.isfinite(pos_col.grad.numpy()))

    pe = MaterialLoader.load_material("polyethylene")
    assert len(pe.dihedral_quadruplets) > 10
    e_pe = MicroscopicEnergy(material=pe, box_size=(40.0, 40.0, 50.0), r_cut=12.0, pad_to_power_of_2=True)
    gen_pe = BoltzmannGenerator(
        flow=Base2CartesianFlow(n_atoms=e_pe.n_particles, n_layers=2, hidden_dim=16),
        energy_fn=e_pe,
        temperature_k=350.0,
        learning_rate=0.005,
        w_torsion=0.5,
        dihedral_quadruplets=pe.dihedral_quadruplets,
    )
    assert np.all(np.isfinite(gen_pe.train(steps=3, batch_size=4)))


def test_microscopic_energy_pbc_wall_coulomb_shifted_force_and_regularization() -> None:
    """LJ dimer min, r_cut mask, PBC minimum image, wall barrier, Coulomb, shifted-force continuous cutoff, and Noe regularization."""
    sigma, eps = 3.4, 119.8
    r_min = (2.0 ** (1.0 / 6.0)) * sigma
    e_fn = MicroscopicEnergy(sigmas=[sigma, sigma], epsilons=[eps, eps], box_size=(30.0, 30.0, 40.0), r_cut=12.0)
    assert math.isclose(
        e_fn.compute_pair_energy(Tensor([[0.0, 0.0, 20.0], [r_min, 0.0, 20.0]]), shift=False).item(), -eps, rel_tol=1e-5
    )
    assert e_fn.compute_pair_energy(Tensor([[0.0, 0.0, 20.0], [16.0, 0.0, 20.0]]), shift=False).item() == 0.0
    assert math.isclose(
        e_fn.compute_pair_energy(Tensor([[5.0, 5.0, 20.0], [5.0 + r_min, 5.0, 20.0]]), shift=False).item(),
        e_fn.compute_pair_energy(Tensor([[0.5, 5.0, 20.0], [30.5 - r_min, 5.0, 20.0]]), shift=False).item(),
        rel_tol=1e-5,
    )

    e_argon = MicroscopicEnergy(material=MaterialLoader.load_material("argon"), box_size=(30.0, 30.0, 40.0))
    assert e_argon.compute_wall_energy(Tensor([[10.0, 10.0, 1.0]])).item() >= 1e6
    assert e_argon.compute_wall_energy(Tensor([[10.0, 10.0, 20.0]])).item() < 0.0

    e_coul = MicroscopicEnergy(
        sigmas=[3.0, 3.0],
        epsilons=[0.0, 0.0],
        charges=[1.0, -1.0],
        box_size=(30.0, 30.0, 40.0),
        r_cut=12.0,
        dielectric_constant=1.0,
    )
    assert math.isclose(
        e_coul.compute_pair_energy(Tensor([[10.0, 10.0, 20.0], [15.0, 10.0, 20.0]]), shift=False).item(),
        -167101.0 / math.sqrt(25.36),
        rel_tol=1e-4,
    )

    p_sf = Tensor([[10.0, 10.0, 20.0], [10.0 + 12.0 - 1e-4, 10.0, 20.0]])
    p_sf.requires_grad = True
    u_sf = e_fn.compute_pair_energy(p_sf, shift=True)
    u_sf.backward()
    assert abs(u_sf.item()) < 1e-4 and float(np.abs(p_sf.grad.numpy()[1, 0])) < 1e-2

    # Noe regularization linear/log/clamp regimes + clash taming + e_high=None toggle
    e_vals = Tensor([-10.0, 10000.0, 20000.0, 1e21])
    e_vals.requires_grad = True
    reg = regularize_energy(e_vals, e_high=10000.0, e_max=1e20)
    reg.sum().backward()
    reg_np, grad_np = reg.numpy(), e_vals.grad.numpy()
    assert math.isclose(reg_np[0], -10.0, rel_tol=1e-5) and math.isclose(
        reg_np[2], 10000.0 + math.log(10001.0), rel_tol=1e-4
    )
    assert math.isclose(grad_np[0], 1.0, rel_tol=1e-5) and abs(grad_np[3]) < 1e-6

    p_clash = Tensor([[15.0, 15.0, 20.0], [15.5, 15.0, 20.0]])
    p_clash.requires_grad = True
    u_cl = MicroscopicEnergy(
        sigmas=[sigma, sigma], epsilons=[eps, eps], box_size=(30.0, 30.0, 40.0), r_cut=12.0, e_high=10000.0
    )(p_clash, shift=True, regularize=True)
    u_cl.backward()
    assert 10000.0 < u_cl.item() < 10100.0 and abs(float(p_clash.grad.numpy()[1, 0])) < 100.0
    fn_noreg = MicroscopicEnergy(
        sigmas=[sigma, sigma], epsilons=[eps, eps], box_size=(30.0, 30.0, 40.0), r_cut=12.0, e_high=None
    )
    assert fn_noreg(p_clash, regularize=True).item() > 1e12


def test_boltzmann_generator_convergence_step_loss_and_mcmc_invariants() -> None:
    """BoltzmannGenerator converges to Gaussian well, matches reverse-KL grads, resets Adam cleanly, and MCMC obeys detailed balance."""
    gen_h = BoltzmannGenerator(
        flow=RealNVPFlow(dim=2, n_layers=4, hidden_dim=32),
        energy_fn=lambda x: 0.5 * 2.0 * (x * x).sum(axis=-1),
        temperature_k=1.0,
        learning_rate=0.03,
    )
    losses_h = gen_h.train(steps=40, batch_size=128)
    assert np.mean(losses_h[-10:]) < np.mean(losses_h[:10])
    s_np = gen_h.sample(n_samples=4_000).numpy()
    assert np.allclose(np.mean(s_np, axis=0), 0.0, atol=0.15) and np.allclose(np.var(s_np, axis=0), 0.5, rtol=0.25)

    # Reverse-KL straight-through gradient parity (no 2x entropy double counting)
    class _QuadF:
        def eval_energy(self, x: Tensor) -> Tensor:
            return 0.5 * (x * x).sum(axis=-1)

        def compute_forces(self, x: Tensor):
            return self.eval_energy(x), -x

        def __call__(self, x: Tensor) -> Tensor:
            return self.eval_energy(x)

    flow_s = RealNVPFlow(dim=4, n_layers=2, hidden_dim=16)
    gen_s = BoltzmannGenerator(flow=flow_s, energy_fn=_QuadF(), temperature_k=300.0, batch_size=8)
    z = Tensor(np.random.default_rng(7).normal(size=(8, 4)).astype(np.float32))
    params = nn.state.get_parameters(flow_s)
    for p in params:
        p.grad = None
    gen_s.compute_loss(z).backward()
    g_ex = [p.grad.numpy().copy() for p in params]
    for p in params:
        p.grad = None
    gen_s._compute_step_loss(z).backward()
    for p, ge in zip(params, g_ex, strict=True):
        np.testing.assert_allclose(p.grad.numpy(), ge, rtol=1e-4, atol=1e-4)
        p.grad = None

    # Uniform flow protocol + reset_parameters non-mutation
    for fl in (
        RealNVPFlow(dim=6, n_layers=2, hidden_dim=16),
        Base2CartesianFlow(n_atoms=2, n_layers=2, hidden_dim=16),
        CompositeFlow(n_atoms=3, n_layers=2, hidden_dim=16),
    ):
        assert isinstance(fl, NormalizingFlow) and np.all(
            np.isfinite(fl.log_prob(fl.forward_eval(fl.sample_latent(4)[0]).x).numpy())
        )
    b1 = MolecularBatch.create_batch([MaterialLoader.load_material("argon")], batch_size=4, target_n_particles=4)
    beta_orig = b1.beta.numpy().copy()
    gen_r = BoltzmannGenerator(
        flow=Base2CartesianFlow(n_atoms=4, n_layers=2, hidden_dim=16),
        energy_fn=MicroscopicEnergy(material=b1, pad_to_128=False),
        batch_size=4,
    )
    gen_r.train(steps=4, batch_size=4)
    gen_r.reset_parameters(
        energy_fn=MicroscopicEnergy(
            material=MolecularBatch.create_batch(
                [MaterialLoader.load_material("water")], batch_size=4, target_n_particles=4
            ),
            pad_to_128=False,
        )
    )
    np.testing.assert_allclose(b1.beta.numpy(), beta_orig)

    # MCMC: NaN proposal rejection, B=1 ensemble shape, detailed balance, and non-aliasing (no duplicate defs!)
    calls = {"n": 0}

    def _flaky_e(x: Tensor) -> Tensor:
        calls["n"] += 1
        base = 0.5 * (x * x).sum(axis=-1)
        return base * float("nan") if calls["n"] >= 2 else base

    gen_nan = BoltzmannGenerator(flow=RealNVPFlow(dim=2, n_layers=0), energy_fn=_flaky_e, batch_size=4)
    out_nan, st_nan = gen_nan.sample_relaxed(n_samples=4, mcmc_steps=3, mcmc_step_size=0.5, return_stats=True)
    assert np.all(np.isfinite(out_nan.numpy())) and st_nan["acceptance_rate"] == 0.0

    gen_b1 = BoltzmannGenerator(
        flow=RealNVPFlow(dim=3, n_layers=2, hidden_dim=16),
        energy_fn=lambda x: 0.5 * (x * x).reshape(x.shape[0], -1).sum(axis=-1),
        batch_size=1,
    )
    assert gen_b1.evaluate_conformer_ensemble(n_samples=2, mcmc_steps=2)["coords"].shape == (2, 1, 1, 3)

    class _IdFlow(BaseFlow):
        dim = 1

        def forward(self, z: Tensor, origin=None):
            del origin
            return z, Tensor.zeros(z.shape[0], dtype=dtypes.float32)

        def inverse(self, x: Tensor):
            return x, Tensor.zeros(x.shape[0], dtype=dtypes.float32)

    gen_db = BoltzmannGenerator(
        flow=_IdFlow(), energy_fn=lambda x: 0.5 * 100.0 * (x * x).sum(axis=-1), temperature_k=100.0, batch_size=128
    )
    samples_db = gen_db.sample_relaxed(n_samples=128, mcmc_steps=25, mcmc_step_size=0.8).numpy().reshape(-1)
    assert 0.72 < float(np.var(samples_db)) < 1.35

    s1 = gen_h.sample_relaxed(n_samples=4, mcmc_steps=2, mcmc_step_size=0.1)
    s1_copy = s1.numpy().copy()
    s2 = gen_h.sample_relaxed(n_samples=4, mcmc_steps=2, mcmc_step_size=0.1)
    assert s1 is not s2 and np.allclose(s1.numpy(), s1_copy, atol=1e-6)
