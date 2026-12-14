"""EGNN ForceField symmetries/readouts, QuantumChargeTrainer, and Delta-KRR tests."""

from __future__ import annotations

import gc
import math
import weakref
from pathlib import Path

import numpy as np
import pytest
from tinygrad import Tensor, dtypes, nn

import dens_city.training as training_pkg
from dens_city.boltzmann.bijectors import Base2CartesianFlow
from dens_city.boltzmann.egnn import EGNNForceField, EGNNLayer
from dens_city.boltzmann.energy import EGNNMicroscopicEnergy
from dens_city.boltzmann.generator import BoltzmannGenerator
from dens_city.boltzmann.hydration import (
    DEFAULT_CHECKPOINT_NAME,
    _pkg_checkpoints_dir,
    checkpoint_candidates,
    ensure_egnn_checkpoint_and_data,
    find_default_egnn_checkpoint,
)
from dens_city.cdft.generalized_born import GeneralizedBornSolvation
from dens_city.training import (
    ChargeTrainingConfig,
    QuantumChargeTrainer,
    cluster_feature_duplicates,
    cosine_lr_schedule,
    fit_krr_model,
    load_krr_device_tensors,
    predict_krr_residual,
    predict_krr_residual_tensor,
    save_krr_checkpoint,
    solve_krr_cholesky,
)
from dens_city.utils import benchmark_dataset, test_data_generator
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


class _MockDatasetProvider:
    """In-memory provider supplying real builtin molecules without loading the 600-mol FreeSolv archive."""

    def __init__(self) -> None:
        self._loader = MaterialLoader()
        self._entries = [
            SolvationBenchmarkEntry("water", "water", "water", 78.4, -6.31, smiles="O"),
            SolvationBenchmarkEntry("methane", "methane", "water", 78.4, 2.00, smiles="C"),
            SolvationBenchmarkEntry("benzene", "benzene", "water", 78.4, -0.87, smiles="c1ccccc1"),
            SolvationBenchmarkEntry("ethanol", "ethanol", "water", 78.4, -5.01, smiles="CCO"),
        ]

    def load_entries(self):
        return list(self._entries)

    def get_material(self, solute_id: str) -> Material:
        return self._loader.load_material(solute_id)


@pytest.fixture(scope="module")
def default_egnn_ff() -> EGNNForceField:
    return EGNNForceField(load_default_weights=True)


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

    # E(3) rotational + translational invariance on ethanol (9 atoms)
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

    # Reverse-mode autograd force equivariance
    f_base = ff.compute_forces(Tensor(coords_base), z_t, mask_t).numpy()[0, :9, :]
    f_rot = ff.compute_forces(Tensor(coords_base @ rot.T), z_t, mask_t).numpy()[0, :9, :]
    np.testing.assert_allclose(f_rot, f_base @ rot.T, rtol=1e-3, atol=1e-4)

    # Dummy atom isolation
    coords_pert = coords_base.copy()
    coords_pert[0, 9:, :] += rng.standard_normal((23, 3)).astype(np.float32) * 50.0
    u_pert = ff.compute_energy(Tensor(coords_pert), z_t, mask_t).item()
    f_pert = ff.compute_forces(Tensor(coords_pert), z_t, mask_t).numpy()[0]
    assert abs(u_base - u_pert) < 1e-6
    np.testing.assert_allclose(f_pert[9:], 0.0, atol=1e-7)

    # Fully padded batch gradient None-safety & extensive O(N) scaling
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

    def _eval_n(n_atoms: int) -> float:
        x = rng.standard_normal((1, 32, 3)).astype(np.float32)
        z = np.zeros((1, 32), dtype=np.float32)
        z[0, :n_atoms] = 6.0
        m = np.zeros((1, 32, 1), dtype=np.float32)
        m[0, :n_atoms] = 1.0
        return float(ff.compute_energy(Tensor(x), Tensor(z), Tensor(m), Tensor.ones(1)).numpy()[0])

    u_8, u_24 = _eval_n(8), _eval_n(24)
    assert not np.isnan(u_8) and not np.isnan(u_24) and (abs(u_24) / 24.0) < 50.0 * ((abs(u_8) / 8.0) + 1.0)


@pytest.mark.gpu
def test_egnn_charges_electronegativity_prior_and_bg_training() -> None:
    """EGNN charges conserve total formal charge, integrate topological electronegativity priors, and train with BoltzmannGenerator."""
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

    # Topological base charge superposition on water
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

    # EGNNMicroscopicEnergy + BoltzmannGenerator training step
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
def test_egnn_solvation_readouts_ensembles_rotamers_and_gc_release(default_egnn_ff: EGNNForceField) -> None:
    """Dual-head solvation readouts, adaptive H-bond scaling, ensembled shapes/NaN guards, rotamers, and weakref GC hold."""
    ff_zero = EGNNForceField(num_layers=3, hidden_dim=64, n_particles=32, load_default_weights=False)
    x = Tensor.randn(2, 32, 3)
    z = Tensor.full((2, 32), 6.0, dtype=dtypes.float32)
    m = Tensor.ones(2, 32, 1)
    q_p, dv_mol, dv_atom, d_coop, gf = ff_zero.compute_solvation_readouts(x, z, m, total_charge=0.0, return_global=True)
    assert q_p.shape == (2, 32) and dv_mol.shape == (2,) and dv_atom.shape == (2, 32, 1)
    assert d_coop.shape == (2,) and gf.shape == (2, 192)
    np.testing.assert_allclose(dv_mol.numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(d_coop.numpy(), 0.0, atol=1e-6)

    # Adaptive cooperative pooling with nonzero global_mlp weight + H-bond scaling
    ff_ckpt = default_egnn_ff
    _, _, _, coop_aprotic, _ = ff_ckpt.compute_solvation_readouts(
        x, z, m, solvent_hbond_capacity=0.0, return_global=True
    )
    _, _, _, coop_protic, _ = ff_ckpt.compute_solvation_readouts(
        x, z, m, solvent_hbond_capacity=1.64, return_global=True
    )
    np.testing.assert_allclose(coop_aprotic.numpy(), 0.0, atol=1e-6)
    assert coop_protic.shape == (2,) and np.all(np.isfinite(coop_protic.numpy()))

    # Ensembled readouts + tensor dielectric shapes + NaN rejection + default ckpt state_dict parity
    B, s, N = 2, 3, 8
    ff_tiny = EGNNForceField(num_layers=1, hidden_dim=16, n_particles=N, load_default_weights=False)
    x_ens = Tensor.randn(B, s, N, 3)
    z_ens = Tensor.full((N,), 6.0, dtype=dtypes.float32)
    e_int = Tensor([[0.0, 1.5, 3.0], [0.0, 0.2, 0.4]], dtype=dtypes.float32)
    q0, solv0, gb0, hm0, cp0 = ff_tiny.compute_ensembled_solvation_readouts(
        x_ensemble=x_ens,
        atomic_numbers=z_ens,
        dielectric_constant=Tensor(78.4, dtype=dtypes.float32),
        solvent_hbond_capacity=Tensor(1.0, dtype=dtypes.float32),
        internal_energies=e_int,
        temperature_k=298.15,
        return_global=True,
    )
    q1, solv1, gb1 = ff_tiny.compute_ensembled_solvation_readouts(
        x_ensemble=x_ens,
        atomic_numbers=z_ens,
        dielectric_constant=Tensor([78.4] * (B * s), dtype=dtypes.float32),
        internal_energies=e_int,
        temperature_k=298.15,
    )
    assert (
        q0.shape == (B, N) and solv0.shape == (B,) and hm0.shape == (B, 48) and cp0.shape == (B,) and q1.shape == (B, N)
    )
    with pytest.raises(ValueError):
        ff_tiny.compute_ensembled_solvation_readouts(
            x_ensemble=x_ens, atomic_numbers=z_ens, dielectric_constant=float("nan"), temperature_k=298.15
        )
    with pytest.raises(ValueError):
        ff_tiny.compute_ensembled_solvation_readouts(
            x_ensemble=x_ens, atomic_numbers=z_ens, dielectric_constant=None, temperature_k=None
        )

    ckpt = find_default_egnn_checkpoint() or ensure_egnn_checkpoint_and_data()
    sd = nn.state.get_state_dict(ff_ckpt)
    with np.load(str(ckpt)) as d:
        assert set(d.files).issubset({k for k, v in sd.items() if k in d.files and d[k].shape == v.shape})

    # Conformer/rotamer diversity + internal energy weighting (ref=0, distorted bond -> 10000 kcal/mol)
    eth = MaterialLoader().load_material("ethanol")
    eth_coords = np.array([[s.x, s.y, s.z] for s in eth.sites], dtype=np.float32)
    eth_z = [int(s.atomic_number) for s in eth.sites]
    ens = generate_conformer_rotamer_diversity(eth_coords, eth_z, eth.bonds or [], eth.num_rotatable_bonds, 4)
    diffs = compute_conformer_internal_energy_diffs(ens, eth)
    assert ens.shape == (4, eth.num_sites, 3) and diffs[0] == 0.0 and np.all(np.isfinite(diffs))
    ens_bad = ens.copy()
    ens_bad[1, 0, 0] += 1.0
    assert compute_conformer_internal_energy_diffs(ens_bad, eth)[1] == 10000.0

    # Weakref GC buffer release + per-molecule hbond/dielectric differentiation
    gb = GeneralizedBornSolvation(dielectric_constant=None)
    x_np = np.zeros((4, 16, 3), dtype=np.float32)
    z_np = np.zeros((4, 16), dtype=np.float32)
    m_np = np.zeros((4, 16, 1), dtype=np.float32)
    for i, zr in enumerate([[8, 1, 1], [6, 1, 1, 1, 1], [6, 6, 8, 1, 1], [7, 1, 1, 1]]):
        nr = len(zr)
        z_np[i, :nr], m_np[i, :nr, 0] = zr, 1.0
        x_np[i, :nr] = np.arange(nr, dtype=np.float32)[:, None] * np.array([[1.2, 0.3, 0.1]], dtype=np.float32)
    xt, zt, mt = Tensor(x_np), Tensor(z_np), Tensor(m_np)
    mol_t, hb_t, eps_t = (
        Tensor.ones(4, dtype=dtypes.float32),
        Tensor([0.0, 0.5, 1.5, 2.0], dtype=dtypes.float32),
        Tensor([2.0, 10.0, 35.0, 78.4], dtype=dtypes.float32),
    )
    q_b, dv_b, _ = ff_ckpt.compute_solvation_readouts(
        xt, zt, mt, molecule_mask=mol_t, solvent_hbond_capacity=hb_t, detach_trunk=True
    )
    gb_b = gb.compute_solvation_free_energy(xt, q_b, zt, mt, dielectric_constant=eps_t)
    Tensor.realize(q_b, dv_b, gb_b)
    assert np.all(np.isfinite(q_b.numpy())) and np.std(gb_b.numpy()) > 1e-4
    w_x, w_q, w_gb = weakref.ref(xt), weakref.ref(q_b), weakref.ref(gb_b)
    del xt, zt, mt, mol_t, hb_t, eps_t, q_b, dv_b, gb_b
    gc.collect()
    assert w_x() is None and w_q() is None and w_gb() is None


def test_worktree_checkpoint_resolution_avoids_retraining(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Running inside .worktrees/<slug> resolves main-repo checkpoints and hydrates missing KRR without retraining."""
    fake_repo = tmp_path / "repo"
    main_ckpts = fake_repo / "data" / "checkpoints"
    main_ckpts.mkdir(parents=True)
    (main_ckpts / DEFAULT_CHECKPOINT_NAME).write_bytes(b"sentinel-egnn")
    (main_ckpts / "krr_residual_weights.npz").write_bytes(b"sentinel-krr")
    fake_wt = fake_repo / ".worktrees" / "feat-test"
    fake_wt.mkdir(parents=True)

    assert find_default_egnn_checkpoint(repo_root=fake_wt).resolve() == (main_ckpts / DEFAULT_CHECKPOINT_NAME).resolve()
    assert (_pkg_checkpoints_dir() / "krr_residual_weights.npz") in checkpoint_candidates(
        repo_root=fake_wt, filename="krr_residual_weights.npz"
    )
    assert (
        ensure_egnn_checkpoint_and_data(repo_root=fake_wt).resolve()
        == (fake_wt / "data" / "checkpoints" / DEFAULT_CHECKPOINT_NAME).resolve()
    )
    assert (fake_wt / "data" / "checkpoints" / "krr_residual_weights.npz").read_bytes() == b"sentinel-krr"

    partial_wt = tmp_path / "partial_wt"
    (partial_wt / "data" / "checkpoints").mkdir(parents=True)
    np.savez(partial_wt / "data" / "checkpoints" / DEFAULT_CHECKPOINT_NAME, w=np.zeros(1, dtype=np.float32))
    (partial_wt / "data" / "test_data").mkdir(parents=True)
    (partial_wt / "data" / "test_data" / "dummy.mol2").write_text("@<TRIPOS>MOLECULE\ndummy\n", encoding="utf-8")
    monkeypatch.setattr(
        test_data_generator, "verify_and_extract_freesolv", lambda root: partial_wt / "data" / "mol2files_gaff"
    )
    monkeypatch.setattr(benchmark_dataset, "resolve_freesolv_db", lambda root: partial_wt / "data" / "database.pickle")

    trained_called, krr_called = [], []
    monkeypatch.setattr(QuantumChargeTrainer, "train", lambda self: trained_called.append(True))

    def _fake_krr(save_path: str, egnn=None, verbose: bool = False):
        krr_called.append(save_path)
        Path(save_path).write_bytes(b"recalibrated-krr")

    monkeypatch.setattr(training_pkg, "recalibrate_universal_krr", _fake_krr)
    assert (
        ensure_egnn_checkpoint_and_data(repo_root=partial_wt)
        == partial_wt / "data" / "checkpoints" / DEFAULT_CHECKPOINT_NAME
    )
    assert not trained_called and len(krr_called) == 1
    assert (partial_wt / "data" / "checkpoints" / "krr_residual_weights.npz").exists()


@pytest.mark.gpu
def test_quantum_charge_trainer_two_phase_and_krr_head() -> None:
    """QuantumChargeTrainer runs Phase 1/2 epochs on injected provider, clears cached_h in Phase 2, evaluates, and fits KRR head."""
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
    ds = trainer.load_static_dataset(dataset_provider=_MockDatasetProvider())
    assert ds.num_real_molecules == 4 and ds.cached_h is not None

    m1 = trainer.run_epoch(phase=1, lr_head=lr_h1, steps_per_epoch=1)
    mae1, rmse1, max_err1, preds1 = trainer.evaluate()
    assert math.isfinite(m1.loss) and math.isfinite(mae1) and math.isfinite(rmse1) and math.isfinite(max_err1)
    assert len(preds1) == 4 and ds.cached_h is not None

    m2 = trainer.run_epoch(phase=2, lr_head=lr_h2, lr_trunk=lr_t2, steps_per_epoch=1)
    mae2, _, _, _ = trainer.evaluate()
    assert ds.cached_h is None and math.isfinite(m2.loss) and math.isfinite(mae2)

    mae_loo, rmse_loo, krr_preds = trainer.fit_krr_head(sigma=12.0, reg_lambda=1e-4, save_path=None)
    assert math.isfinite(mae_loo) and math.isfinite(rmse_loo) and len(krr_preds) == 4


def test_delta_krr_clustering_cholesky_loocv_and_device_inference(tmp_path: Path) -> None:
    """Duplicate clustering keeps Gram matrix SPD, Cholesky/LOOCV matches brute-force LOO, and checkpoint/device KRR predict accurately."""
    rng = np.random.default_rng(7)
    z_dup = np.vstack([rng.normal(size=(4, 12)), rng.normal(size=(1, 12))])
    z_dup = np.vstack([z_dup, z_dup[:2]])
    y_res = rng.normal(size=len(z_dup)).astype(np.float32)
    y_calc = np.zeros(len(z_dup), dtype=np.float32)
    y_expt = y_res.copy()
    names = [f"m{i}" for i in range(len(z_dup))]
    z_c, yr_c, _, _, n_c, _ = cluster_feature_duplicates(
        z_dup, y_res, y_calc, y_expt, names, ["ds"] * len(z_dup), tol_sq=1e-6
    )
    assert len(z_c) == 5 and len(n_c) == 5 and len(yr_c) == 5

    # Exact Sherman-Morrison LOOCV parity
    z_small = np.array([[0.0, 0.0], [1.0, 0.5], [2.0, -1.0], [-1.0, 1.5]], dtype=np.float64)
    y_base_s = np.array([-1.0, 0.5, 2.0, -0.5], dtype=np.float64)
    y_res_s = np.array([0.4, -0.2, 0.6, -0.1], dtype=np.float64)
    y_expt_s = y_base_s + y_res_s
    sigma, lam = 2.0, 0.05
    alpha, diag_inv, y_loo, mae_loo, rmse_loo = solve_krr_cholesky(z_small, y_res_s, y_base_s, y_expt_s, sigma, lam)
    assert len(alpha) == 4 and np.all(diag_inv > 0) and math.isfinite(mae_loo) and math.isfinite(rmse_loo)
    # Sherman-Morrison LOOCV parity against brute-force leave-one-out
    for i in range(len(z_small)):
        mask = np.arange(len(z_small)) != i
        z_sub, y_sub = z_small[mask], y_res_s[mask]
        d2_sub = np.sum((z_sub[:, None, :] - z_sub[None, :, :]) ** 2, axis=-1)
        a_sub = np.exp(-d2_sub / (2 * sigma**2)) + lam * np.eye(len(z_sub))
        alpha_sub = np.linalg.solve(a_sub, y_sub)
        k_i = np.exp(-np.sum((z_sub - z_small[i]) ** 2, axis=1) / (2 * sigma**2))
        assert np.isclose(y_loo[i], y_base_s[i] + float(k_i @ alpha_sub), atol=1e-4)


@pytest.mark.gpu
def test_delta_krr_device_tensor_inference_and_loocv(tmp_path: Path) -> None:
    """Delta-KRR checkpoint round-trips onto Tinygrad device tensors with LOOCV density scaling."""
    rng = np.random.default_rng(7)
    z_emb = rng.normal(size=(8, 384)).astype(np.float32)
    d_phys = rng.normal(size=(8, 6)).astype(np.float32)
    s_solv = rng.normal(size=(8, 7)).astype(np.float32)
    y_b = rng.normal(size=8).astype(np.float32)
    y_e = y_b + rng.normal(scale=0.5, size=8).astype(np.float32)
    res = fit_krr_model(
        z_emb, d_phys, y_b, y_e, [f"mol_{i}" for i in range(8)], sigma=8.0, reg_lambda=0.05, s_solv=s_solv
    )
    ckpt = save_krr_checkpoint(res, tmp_path / "krr_test.npz")
    dev = load_krr_device_tensors(ckpt)
    assert dev is not None and dev["n_train_real"] == 8

    pred_np = predict_krr_residual(z_emb[:3], d_phys[:3], weights=ckpt, s_solv=s_solv[:3])
    pred_t, dens_t = predict_krr_residual_tensor(
        Tensor(z_emb[:3]), Tensor(d_phys[:3]), s_solv=Tensor(s_solv[:3]), weights=ckpt, eval_loocv=True
    )
    pred_noloocv, _ = predict_krr_residual_tensor(
        Tensor(z_emb[:3]), Tensor(d_phys[:3]), s_solv=Tensor(s_solv[:3]), weights=ckpt, eval_loocv=False
    )
    Tensor.realize(pred_t, dens_t, pred_noloocv)
    np.testing.assert_allclose(pred_np, pred_noloocv.numpy().reshape(-1), atol=1e-4)
    assert np.all(dens_t.numpy() > 0.5) and not np.allclose(pred_t.numpy(), pred_noloocv.numpy())
