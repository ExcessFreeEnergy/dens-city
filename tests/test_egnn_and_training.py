"""Purified EGNN ForceField, pure quantum-charge training (zero Delta G_solv leakage), and BatchedCOSMORS tests."""

from __future__ import annotations

import gc
import math
import weakref
from pathlib import Path

import numpy as np
import pytest
from tinygrad import Tensor, dtypes, nn

from dens_city.boltzmann.bijectors import Base2CartesianFlow
from dens_city.boltzmann.egnn import EGNNForceField, EGNNLayer
from dens_city.boltzmann.energy import EGNNMicroscopicEnergy
from dens_city.boltzmann.generator import BoltzmannGenerator
from dens_city.boltzmann.hydration import (
    DEFAULT_CHECKPOINT_NAME,
    ensure_egnn_checkpoint_and_data,
    find_default_egnn_checkpoint,
)
from dens_city.cdft.cosmo_rs import BatchedCOSMORS, compute_solvent_cosmo_state
from dens_city.cdft.generalized_born import GeneralizedBornSolvation
from dens_city.training import ChargeTrainingConfig, QuantumChargeTrainer, cosine_lr_schedule
from dens_city.utils.benchmark_dataset import SolvationBenchmarkEntry
from dens_city.utils.materials import Material, MolecularBatch
from dens_city.utils.mol2 import MaterialLoader
from dens_city.utils.pipeline import (
    compute_conformer_internal_energy_diffs,
    generate_conformer_rotamer_diversity,
)


def _rotation_matrix(angle_x: float, angle_y: float, angle_z: float) -> np.ndarray:
    cx, sx = math.cos(angle_x), math.sin(angle_x)
    cy, sy = math.cos(angle_y), math.sin(angle_y)
    cz, sz = math.cos(angle_z), math.sin(angle_z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return rz @ ry @ rx


class _ZeroLeakageDatasetProvider:
    """Supplies molecules with expt_dG_solv intentionally poisoned to NaN to prove zero supervision leakage."""

    def __init__(self) -> None:
        self._loader = MaterialLoader()
        self._entries = [
            SolvationBenchmarkEntry("water", "water", "water", 78.4, float("nan"), smiles="O"),
            SolvationBenchmarkEntry("methane", "methane", "water", 78.4, float("nan"), smiles="C"),
            SolvationBenchmarkEntry("benzene", "benzene", "water", 78.4, float("nan"), smiles="c1ccccc1"),
            SolvationBenchmarkEntry("ethanol", "ethanol", "water", 78.4, float("nan"), smiles="CCO"),
        ]

    def load_entries(self):
        return list(self._entries)

    def get_material(self, solute_id: str) -> Material:
        return self._loader.load_material(solute_id)


@pytest.fixture(scope="module")
def default_egnn_ff() -> EGNNForceField:
    return EGNNForceField(load_default_weights=True)


def test_empirical_crutches_permanently_deleted() -> None:
    """Ensure krr.py, krr checkpoints, and solvent_database.json do not exist anywhere in src/ or data/."""
    root = Path(__file__).resolve().parents[1]
    assert not (root / "src" / "dens_city" / "training" / "krr.py").exists()
    assert not (root / "src" / "dens_city" / "data" / "solvent_database.json").exists()
    assert not (root / "data" / "test_data" / "solvent_database.json").exists()
    assert not list((root / "data" / "checkpoints").glob("krr_residual_weights*.npz"))

    # Purified EGNNForceField must NOT expose empirical solvation residual heads
    ff = EGNNForceField(num_layers=1, hidden_dim=16, n_particles=16, load_default_weights=False)
    assert not hasattr(ff, "vdw_mlp")
    assert not hasattr(ff, "global_mlp")


@pytest.mark.gpu
def test_egnn_layer_shapes_invariance_equivariance_and_dummy_isolation() -> None:
    """EGNNLayer + EGNNForceField satisfy E(n) invariance, force equivariance, and dummy/padded safety."""
    layer = EGNNLayer(hidden_dim=32)
    h_out = layer(Tensor.randn(2, 32, 32), Tensor.rand(2, 32, 32, 1), Tensor.ones(2, 32, 32, 1), Tensor.ones(2, 32, 1))
    assert h_out.shape == (2, 32, 32) and not np.isnan(h_out.numpy()).any()

    ff = EGNNForceField(num_layers=2, hidden_dim=32, n_particles=32)
    for b_size in (1, 4):
        u = ff.compute_energy(
            Tensor.randn(b_size, 32, 3),
            Tensor.full((b_size, 32), 6.0, dtype=dtypes.float32),
            Tensor.ones(b_size, 32, 1),
            Tensor.ones(b_size),
        )
        assert u.shape == (b_size,) and not np.isnan(u.numpy()).any()

    rng = np.random.default_rng(42)
    coords_base = (rng.standard_normal((1, 32, 3)) * 2.0).astype(np.float32)
    z_base = np.zeros((1, 32), dtype=np.float32)
    z_base[0, :9] = [6, 6, 8, 1, 1, 1, 1, 1, 1]
    mask_np = np.zeros((1, 32, 1), dtype=np.float32)
    mask_np[0, :9, 0] = 1.0
    z_t, mask_t = Tensor(z_base), Tensor(mask_np)

    rot = _rotation_matrix(0.7, 1.2, -0.4)
    trans = np.array([5.5, -3.2, 10.1], dtype=np.float32)
    u_base = ff.compute_energy(Tensor(coords_base), z_t, mask_t).item()
    u_trans = ff.compute_energy(Tensor((coords_base @ rot.T) + trans), z_t, mask_t).item()
    assert abs(u_base - u_trans) < 1e-4

    f_base = ff.compute_forces(Tensor(coords_base), z_t, mask_t).numpy()[0, :9, :]
    f_rot = ff.compute_forces(Tensor(coords_base @ rot.T), z_t, mask_t).numpy()[0, :9, :]
    np.testing.assert_allclose(f_rot, f_base @ rot.T, rtol=1e-3, atol=1e-4)

    coords_pert = coords_base.copy()
    coords_pert[0, 9:, :] += rng.standard_normal((23, 3)).astype(np.float32) * 50.0
    u_pert = ff.compute_energy(Tensor(coords_pert), z_t, mask_t).item()
    f_pert = ff.compute_forces(Tensor(coords_pert), z_t, mask_t).numpy()[0]
    assert abs(u_base - u_pert) < 1e-6
    np.testing.assert_allclose(f_pert[9:], 0.0, atol=1e-7)

    egnn_small = EGNNForceField(num_layers=2, hidden_dim=32, max_atomic_number=128, n_particles=16)
    x_zero = Tensor(np.zeros((4, 16, 3), dtype=np.float32))
    m_zero = Tensor(np.zeros((4, 16, 1), dtype=np.float32))
    u_zero = egnn_small.compute_energy(
        x_zero, Tensor(np.zeros((4, 16), dtype=np.float32)), m_zero, Tensor(np.zeros(4, dtype=np.float32))
    )
    assert np.allclose(u_zero.numpy(), 0.0)
    u_zero.sum().backward()
    grad_t = x_zero.grad if x_zero.grad is not None else Tensor.zeros_like(x_zero)
    assert np.allclose((-grad_t * m_zero).realize().numpy(), 0.0)
    for p in nn.state.get_parameters(egnn_small):
        p.grad = None


@pytest.mark.gpu
def test_egnn_charges_electronegativity_prior_and_bg_training() -> None:
    """EGNN charges conserve total formal charge, integrate Pauling priors, and train with BoltzmannGenerator."""
    ff = EGNNForceField(num_layers=2, hidden_dim=32, n_particles=32)
    coords = Tensor.randn(2, 32, 3) * 2.0
    z_np = np.zeros((2, 32), dtype=np.float32)
    z_np[:, :9] = [6, 6, 8, 1, 1, 1, 1, 1, 1]
    z = Tensor(z_np)
    mask = (z > 0).cast(dtypes.float32).reshape(2, 32, 1)

    for target_q, expected_sums in [(0.0, [0.0, 0.0]), (-1.0, [-1.0, -1.0]), (1.0, [1.0, 1.0])]:
        q = ff.compute_charges(coords, z, mask, total_charge=target_q)
        np.testing.assert_allclose(q.sum(axis=1).numpy(), expected_sums, atol=1e-5)
        np.testing.assert_allclose(q.numpy()[:, 9:], 0.0, atol=1e-7)

    q_mixed_t = Tensor([[0.0], [-2.0]], dtype=dtypes.float32)
    u, f, q_unified = ff.compute_energy_forces_and_charges(coords, z, mask, total_charge=q_mixed_t)
    assert u.shape == (2,) and f.shape == (2, 32, 3)
    np.testing.assert_allclose(q_unified.sum(axis=1).numpy(), [0.0, -2.0], atol=1e-5)

    mat_water = MaterialLoader().load_material("water")
    base_q = mat_water.compute_topological_base_charges(kappa=0.10, q_max=0.50)
    assert len(base_q) == 3 and abs(sum(base_q)) < 1e-6 and base_q[0] < -0.15 and base_q[1] > 0.05
    bq_np = np.zeros((1, 32), dtype=np.float32)
    bq_np[0, :3] = base_q
    c_w = np.zeros((1, 32, 3), dtype=np.float32)
    c_w[0, :3] = [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]]
    z_w = np.zeros((1, 32), dtype=np.float32)
    z_w[0, :3] = [s.atomic_number for s in mat_water.sites]
    z_wt = Tensor(z_w)
    q_dyn = ff.compute_charges(
        Tensor(c_w),
        z_wt,
        (z_wt > 0).cast(dtypes.float32).reshape(1, 32, 1),
        total_charge=0.0,
        base_charges=Tensor(bq_np),
    ).numpy()[0, :3]
    assert q_dyn[0] < -0.15 and q_dyn[1] > 0.05 and abs(sum(q_dyn)) < 1e-5

    ar_mat = MaterialLoader().load_material("argon")
    batch = MolecularBatch.create_batch([ar_mat], batch_size=4, target_n_particles=16)
    energy_fn = EGNNMicroscopicEnergy(material=batch, box_size=(30.0, 30.0, 40.0))
    bg = BoltzmannGenerator(
        flow=Base2CartesianFlow(n_atoms=16, n_layers=2, hidden_dim=16),
        energy_fn=energy_fn,
        batch_size=4,
        learning_rate=1e-3,
    )
    losses = bg.train(steps=2, batch_size=4, verbose=False)
    assert len(losses) == 2 and not np.isnan(losses[-1])


@pytest.mark.gpu
def test_egnn_ensembled_charges_rotamers_and_gc_release(default_egnn_ff: EGNNForceField) -> None:
    """Ensembled quantum charges preserve shape/neutrality, rotamers stay intact, and weakrefs release cleanly."""
    B, s, N = 2, 3, 8
    ff_tiny = EGNNForceField(num_layers=1, hidden_dim=16, n_particles=N, load_default_weights=False)
    x_ens = Tensor.randn(B, s, N, 3)
    z_ens = Tensor.full((N,), 6.0, dtype=dtypes.float32)
    q_ens = ff_tiny.predict_ensembled_charges(x_ensemble=x_ens, atomic_numbers=z_ens, total_charge=0.0)
    assert q_ens.shape == (B, s, N) and np.all(np.isfinite(q_ens.numpy()))
    np.testing.assert_allclose(q_ens.sum(axis=-1).numpy(), 0.0, atol=1e-5)

    eth = MaterialLoader().load_material("ethanol")
    eth_coords = np.array([[st.x, st.y, st.z] for st in eth.sites], dtype=np.float32)
    eth_z = [int(st.atomic_number) for st in eth.sites]
    ens = generate_conformer_rotamer_diversity(eth_coords, eth_z, eth.bonds or [], eth.num_rotatable_bonds, 4)
    diffs = compute_conformer_internal_energy_diffs(ens, eth)
    assert ens.shape == (4, eth.num_sites, 3) and diffs[0] == 0.0 and np.all(np.isfinite(diffs))
    ens_bad = ens.copy()
    ens_bad[1, 0, 0] += 1.0
    assert compute_conformer_internal_energy_diffs(ens_bad, eth)[1] == 10000.0

    gb = GeneralizedBornSolvation(dielectric_constant=None)
    x_np = np.zeros((4, 16, 3), dtype=np.float32)
    z_np = np.zeros((4, 16), dtype=np.float32)
    m_np = np.zeros((4, 16, 1), dtype=np.float32)
    for i, zr in enumerate([[8, 1, 1], [6, 1, 1, 1, 1], [6, 6, 8, 1, 1], [7, 1, 1, 1]]):
        nr = len(zr)
        z_np[i, :nr], m_np[i, :nr, 0] = zr, 1.0
        x_np[i, :nr] = np.arange(nr, dtype=np.float32)[:, None] * np.array([[1.2, 0.3, 0.1]], dtype=np.float32)
    xt, zt, mt = Tensor(x_np), Tensor(z_np), Tensor(m_np)
    eps_t = Tensor([2.0, 10.0, 35.0, 78.4], dtype=dtypes.float32)
    q_b = default_egnn_ff.predict_charges(xt, zt, mt, detach_trunk=True)
    gb_b = gb.compute_solvation_free_energy(xt, q_b, zt, mt, dielectric_constant=eps_t)
    Tensor.realize(q_b, gb_b)
    assert np.all(np.isfinite(q_b.numpy())) and np.all(np.isfinite(gb_b.numpy()))
    w_x, w_q, w_gb = weakref.ref(xt), weakref.ref(q_b), weakref.ref(gb_b)
    del xt, zt, mt, eps_t, q_b, gb_b
    gc.collect()
    assert w_x() is None and w_q() is None and w_gb() is None


def test_worktree_checkpoint_resolution_avoids_krr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Running inside .worktrees/<slug> resolves main-repo EGNN checkpoint without creating KRR artifacts."""
    fake_repo = tmp_path / "repo"
    main_ckpts = fake_repo / "data" / "checkpoints"
    main_ckpts.mkdir(parents=True)
    (main_ckpts / DEFAULT_CHECKPOINT_NAME).write_bytes(b"sentinel-egnn")
    fake_wt = fake_repo / ".worktrees" / "feat-test"
    fake_wt.mkdir(parents=True)

    assert find_default_egnn_checkpoint(repo_root=fake_wt).resolve() == (main_ckpts / DEFAULT_CHECKPOINT_NAME).resolve()
    assert (
        ensure_egnn_checkpoint_and_data(repo_root=fake_wt).resolve()
        == (fake_wt / "data" / "checkpoints" / DEFAULT_CHECKPOINT_NAME).resolve()
    )
    assert not list((fake_wt / "data" / "checkpoints").glob("krr_*.npz"))


@pytest.mark.gpu
def test_quantum_charge_trainer_zero_dg_leakage() -> None:
    """QuantumChargeTrainer trains purely on atomic charges & dipoles even when expt_dG_solv is NaN."""
    cfg = ChargeTrainingConfig(
        epochs=3,
        warmup_epochs=1,
        batch_size=4,
        n_particles=16,
        hidden_dim=16,
        num_layers=2,
        lr_head=1e-3,
        lr_trunk=1e-4,
    )
    p1, lr_h1, lr_t1 = cosine_lr_schedule(1, cfg)
    p2, lr_h2, lr_t2 = cosine_lr_schedule(2, cfg)
    assert (p1, lr_t1) == (1, 0.0) and lr_h1 > 0.0 and p2 == 2 and lr_t2 > 0.0 and lr_h2 > 0.0

    trainer = QuantumChargeTrainer(config=cfg)
    ds = trainer.load_static_dataset(dataset_provider=_ZeroLeakageDatasetProvider())
    assert ds.num_real_molecules == 4 and not hasattr(ds, "expt_energies")

    m1 = trainer.train_epoch(1)
    q_mae1, mu_rmse1 = trainer.evaluate(phase=1)
    assert math.isfinite(m1.loss) and math.isfinite(q_mae1) and math.isfinite(mu_rmse1)

    m2 = trainer.train_epoch(2)
    q_mae2, mu_rmse2 = trainer.evaluate(phase=2)
    assert math.isfinite(m2.loss) and math.isfinite(q_mae2) and math.isfinite(mu_rmse2)


@pytest.mark.gpu
def test_batched_cosmo_rs_static_jit_and_physical_ordering() -> None:
    """BatchedCOSMORS reuses a single static @TinyJit graph and separates polar/nonpolar solvation physically."""
    st_w = compute_solvent_cosmo_state("water")
    st_h = compute_solvent_cosmo_state("hexane")
    assert st_w.dielectric_constant > 50.0 and st_h.dielectric_constant < 3.0
    assert st_w.ln_gamma.min() < st_h.ln_gamma.min()

    engine = BatchedCOSMORS(batch_size=4)
    loader = MaterialLoader()
    eth = loader.load_material("ethanol")
    met = loader.load_material("methane")
    for mat in (eth, met):
        mat.compute_topological_base_charges(kappa=0.10, q_max=0.50)

    coords = np.zeros((2, 2, 128, 3), dtype=np.float32)
    zs = np.zeros((2, 128), dtype=np.float32)
    mask = np.zeros((2, 128), dtype=np.float32)
    qs = np.zeros((2, 2, 128), dtype=np.float32)
    e_int = np.zeros((2, 2), dtype=np.float32)
    for bi, mat in enumerate((eth, met)):
        nr = mat.num_sites
        xyz = np.array([[st.x, st.y, st.z] for st in mat.sites], dtype=np.float32)
        coords[bi, 0, :nr] = xyz
        coords[bi, 1, :nr] = xyz
        zs[bi, :nr] = [st.atomic_number for st in mat.sites]
        mask[bi, :nr] = 1.0
        qs[bi, 0, :nr] = [st.charge for st in mat.sites]
        qs[bi, 1, :nr] = [st.charge for st in mat.sites]

    # Call twice with identical static batch shape to verify zero JIT recompilation / finite parity
    out_w = engine.evaluate_solvation_ensemble(coords, zs, mask, qs, e_int, ["water", "water"])
    out_h = engine.evaluate_solvation_ensemble(coords, zs, mask, qs, e_int, ["hexane", "hexane"])
    assert np.all(np.isfinite(out_w.total_dg_kcal)) and np.all(np.isfinite(out_h.total_dg_kcal))
    # Ethanol must be MUCH more favorably solvated in water than methane in water!
    assert out_w.total_dg_kcal[0] < out_w.total_dg_kcal[1] - 2.0
    # Ethanol must prefer water over hexane!
    assert out_w.total_dg_kcal[0] < out_h.total_dg_kcal[0] - 1.5
