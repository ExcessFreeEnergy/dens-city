"""Consolidated GPU & regression tests for batched ingestion, BatchedLBFGS, TinyJit invariants, and NV GP-FIFO barriers."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from tinygrad import Device, Tensor, TinyJit, dtypes, nn
from tinygrad.runtime.ops_nv import NVCommandQueue
from tinygrad.runtime.support.system import System

import dens_city as dens_city_pkg  # noqa: F401
from dens_city.boltzmann.bijectors import (
    Base2CartesianFlow,
    ZMatrixBijector,
    compute_torsion_boundary_penalty,
)
from dens_city.boltzmann.egnn import EGNNForceField
from dens_city.boltzmann.energy import (
    EGNNMicroscopicEnergy,
    MicroscopicEnergy,
    get_or_create_egnn_energy,
)
from dens_city.boltzmann.generator import BoltzmannGenerator
from dens_city.boltzmann.lbfgs import BatchedLBFGS
from dens_city.boltzmann.prior import CDFTBaseDistribution
from dens_city.utils.materials import AtomSite, Material, MolecularBatch
from dens_city.utils.mol2 import MaterialLoader


def _make_egnn_batch(
    batch_size: int,
    n_particles: int,
    eff_sigma: float,
    z_val: float = 6.0,
    base_q: float = 0.05,
    active_mols: int | None = None,
) -> SimpleNamespace:
    n_act = batch_size if active_mols is None else active_mols
    z_np = np.zeros((batch_size, n_particles), dtype=np.float32)
    mask_np = np.zeros((batch_size, n_particles), dtype=np.float32)
    mol_np = np.zeros(batch_size, dtype=np.float32)
    bq_np = np.zeros((batch_size, n_particles), dtype=np.float32)
    z_np[:n_act, :] = z_val
    mask_np[:n_act, :] = 1.0
    mol_np[:n_act] = 1.0
    bq_np[:n_act, 0], bq_np[:n_act, 1] = base_q, -base_q
    return SimpleNamespace(
        batch_size=batch_size,
        n_particles=n_particles,
        atomic_numbers=Tensor(z_np, dtype=dtypes.float32).realize(),
        atom_mask=Tensor(mask_np, dtype=dtypes.float32).realize(),
        molecule_mask=Tensor(mol_np, dtype=dtypes.float32).realize(),
        base_charges=Tensor(bq_np, dtype=dtypes.float32).realize(),
        materials=[SimpleNamespace(effective_sigma=eff_sigma)],
    )


@pytest.mark.gpu
def test_batched_ingestion_dummy_isolation_and_generator() -> None:
    """MolecularBatch stacks fixed (B=32, 128) arrays, zeroes dummy molecules in MicroscopicEnergy, and trains cleanly."""
    batch = MolecularBatch.create_batch(
        [MaterialLoader.load_material("argon"), MaterialLoader.load_material("water")],
        batch_size=32,
        target_n_particles=128,
    )
    assert (
        batch.atom_mask.numpy()[0, 0] == 1.0
        and np.all(batch.molecule_mask.numpy()[2:] == 0.0)
        and np.all(batch.atom_mask.numpy()[2:] == 0.0)
    )

    e_fn = MicroscopicEnergy(material=batch, pad_to_128=True)
    u_eval = e_fn.eval_energy(Tensor.randn(32, 128, 3) * 5.0 + 15.0).numpy()
    assert np.all(np.isfinite(u_eval)) and np.all(u_eval[2:] == 0.0)

    gen = BoltzmannGenerator(
        flow=Base2CartesianFlow(n_atoms=128, n_layers=2, hidden_dim=32), energy_fn=e_fn, prior=None, batch_size=32
    )
    assert np.all(np.isfinite(gen.train(steps=3, batch_size=32, verbose=False)))
    assert gen.sample(n_samples=32, return_all_pad=True).shape == (32, 128, 3)


@pytest.mark.gpu
def test_batched_lbfgs_convergence_masking_autodiff_and_non_aliasing() -> None:
    """BatchedLBFGS minimizes quadratic bowls, masks converged items, matches finite-diff grads, rejects NaNs, and isolates JIT history."""
    weights = Tensor(np.linspace(1.0, 100.0, 24, dtype=np.float32)[np.newaxis, :])
    np.random.seed(42)
    res_q = BatchedLBFGS(m=5, max_iter=50, grad_tol=1e-3, lr=1.0, verbose=False).minimize(
        lambda x: 0.5 * (weights * (x.reshape(4, -1) ** 2)).sum(axis=-1),
        np.random.randn(4, 8, 3).astype(np.float32),
    )
    assert np.all(res_q.final_energies < 1e-3) and np.all(res_q.converged)

    x_m = np.zeros((2, 4, 3), dtype=np.float32)
    x_m[1] = 0.5
    res_m = BatchedLBFGS(m=4, max_iter=25, grad_tol=1e-3, lr=0.5, verbose=False).minimize(
        lambda x: (x.reshape(2, -1) ** 2).sum(axis=-1), x_m
    )
    assert (
        np.linalg.norm(res_m.x_relaxed[0]) < 1e-5
        and np.linalg.norm(res_m.x_relaxed[1]) < 1e-2
        and np.all(res_m.converged)
    )

    # Finite-diff gradient parity on step 1 (single batched evaluation over all 12 +/-eps perturbations)
    x_np = np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]], dtype=np.float32)

    def _pot(x: Tensor) -> Tensor:
        return (((x[:, 0, :] - x[:, 1, :]) ** 2).sum(axis=-1) - 4.0) ** 2

    eps = 1e-4
    x_pert = np.repeat(x_np.reshape(1, 6), 12, axis=0)
    for i in range(6):
        x_pert[i, i] += eps
        x_pert[6 + i, i] -= eps
    u_pert = _pot(Tensor(x_pert.reshape(12, 2, 3))).numpy()
    g_num = ((u_pert[:6] - u_pert[6:]) / (2.0 * eps)).reshape(1, 6)
    res_fd = BatchedLBFGS(max_iter=1, grad_tol=1e-9, lr=1e-5, max_step=1000.0, use_jit=False).minimize(_pot, x_np)
    np.testing.assert_allclose((x_np - res_fd.x_relaxed).reshape(1, -1) / 1e-5, g_num, rtol=1e-2, atol=1e-1)

    # NaN safety + cusp rollback + dummy NaN gradient isolation + non-aliased block history
    res_nan = BatchedLBFGS(max_iter=3, grad_tol=1e-2, use_jit=False).minimize(
        lambda x: (x * float("nan")).sum(axis=(1, 2)), np.ones((2, 4, 3), dtype=np.float32)
    )
    assert not np.any(res_nan.converged)

    def _dummy_nan_e(x: Tensor) -> Tensor:
        return 0.5 * (x[:, :2, :] * x[:, :2, :]).sum(axis=(1, 2)) + (x[:, 2:, :].abs().sum(axis=(1, 2)) < -1.0).where(
            0.0, 0.0
        )

    assert np.all(
        BatchedLBFGS(m=3, max_iter=15, grad_tol=1e-3, lr=0.5, max_step=2.0, use_jit=False)
        .minimize(
            _dummy_nan_e,
            np.full((2, 4, 3), 2.0, dtype=np.float32),
            atom_mask=np.array([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=np.float32),
        )
        .converged
    )

    scales = Tensor([1.0, 5.0, 10.0], dtype=dtypes.float32).reshape(1, 1, 3)
    lbfgs_j = BatchedLBFGS(m=4, max_iter=7, grad_tol=1e-4, lr=0.5, max_step=2.0, use_jit=True)
    lbfgs_e = BatchedLBFGS(m=4, max_iter=7, grad_tol=1e-4, lr=0.5, max_step=2.0, use_jit=False)
    r_a = lbfgs_j.minimize(lambda x: 0.5 * (scales * x * x).sum(axis=(1, 2)), np.full((2, 4, 3), 2.5, dtype=np.float32))
    snap = r_a.x_relaxed.copy()
    r_b = lbfgs_j.minimize(
        lambda x: 0.5 * (scales * x * x).sum(axis=(1, 2)), np.full((2, 4, 3), -1.2, dtype=np.float32)
    )
    np.testing.assert_allclose(r_a.x_relaxed, snap, atol=0.0)
    np.testing.assert_allclose(
        r_b.final_energies,
        lbfgs_e.minimize(
            lambda x: 0.5 * (scales * x * x).sum(axis=(1, 2)), np.full((2, 4, 3), -1.2, dtype=np.float32)
        ).final_energies,
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.gpu
def test_tinyjit_energy_reset_aba_weight_invalidation_and_mixed_dtype(tmp_path: Any) -> None:
    """MicroscopicEnergy/EGNN JIT kernels isolate views, survive batch/ABA/single switches, reflect load_weights, and isolate mixed dtypes."""
    rng = np.random.default_rng(11)
    e_fn = MicroscopicEnergy(
        sigmas=[3.4] * 32, epsilons=[119.8] * 32, box_size=(30.0, 30.0, 40.0), r_cut=12.0, pad_to_128=False
    )
    pos_a = Tensor(rng.uniform(4.0, 26.0, size=(2, 32, 3)).astype(np.float32)).realize()
    pos_b = Tensor(rng.uniform(8.0, 22.0, size=(2, 32, 3)).astype(np.float32)).realize()
    u_a = e_fn.eval_energy(pos_a).numpy().copy()
    _ = e_fn.eval_energy(pos_b).numpy()
    np.testing.assert_allclose(e_fn.eval_energy(pos_a[0].realize()).item(), u_a[0], rtol=1e-5, atol=1e-5)
    assert (
        e_fn.eval_energy(Tensor(pos_a.numpy().astype(np.float64), dtype=dtypes.float64).realize()).dtype
        == dtypes.float64
    )

    # Short-range overlapping repulsive force parity
    u_sh, f_sh = MicroscopicEnergy(
        sigmas=[3.4, 3.4],
        epsilons=[119.8, 119.8],
        box_size=(30.0, 30.0, 40.0),
        r_cut=12.0,
        pad_to_128=False,
        e_high=1e4,
    ).compute_forces(Tensor([[15.0, 15.0, 20.0], [15.25, 15.0, 20.0]], dtype=dtypes.float32), regularize=True)
    assert np.isfinite(u_sh.item()) and f_sh.numpy()[0, 0] < -1.0 and f_sh.numpy()[1, 0] > 1.0

    # EGNN reset_batch isolation, ABA safety, single->batched transition, singleton cache
    ff = EGNNForceField(hidden_dim=16, num_layers=1, load_default_weights=False)
    b1 = _make_egnn_batch(2, 4, 2.0, 6.0, 0.05)
    b2 = _make_egnn_batch(2, 4, 9.0, 8.0, 0.15)
    b1_z = b1.atomic_numbers.numpy().copy()
    e_egnn = EGNNMicroscopicEnergy(material=b1, egnn_ff=ff, box_size=(30.0, 30.0, 40.0))

    @TinyJit
    def _jit_tot(p: Tensor) -> Tensor:
        return e_egnn(p).realize()

    pos_4 = Tensor(rng.uniform(10.0, 14.0, size=(2, 4, 3)).astype(np.float32)).realize()
    for _ in range(3):
        _ = _jit_tot(pos_4)
    u1 = _jit_tot(pos_4).numpy().copy()
    e_egnn.reset_batch(b2)
    np.testing.assert_allclose(b1.atomic_numbers.numpy(), b1_z, atol=0.0)
    assert not np.allclose(u1, _jit_tot(pos_4).numpy())

    # ABA B=2 -> B=3 -> B=2 masked
    lb = BatchedLBFGS(m=3, max_iter=2, grad_tol=1e-4, lr=0.1, max_step=0.1, use_jit=True)
    _ = lb.minimize(e_egnn, pos_4.numpy(), atom_mask=b2.atom_mask)
    e_egnn.reset_batch(_make_egnn_batch(3, 4, 4.0))
    b2m = _make_egnn_batch(2, 4, 9.0, active_mols=1)
    e_egnn.reset_batch(b2m)
    assert abs(float(lb.minimize(e_egnn, pos_4.numpy(), atom_mask=b2m.atom_mask).final_energies[1])) < 1e-5

    # Single Material reset -> batched reset & singleton cache
    mat_co = Material(
        name="CO",
        identifier="co_t",
        dimension_mode="3D_MOLECULAR",
        sites=[
            AtomSite("C1", "c3", 0.0, 0.0, 15.0, 0.0, 3.4, 0.1, 120.0, 12.0, atomic_number=6),
            AtomSite("O1", "oh", 1.2, 0.0, 15.0, 0.0, 3.1, 0.15, 150.0, 16.0, atomic_number=8),
        ],
    )
    e_egnn.reset_batch(mat_co)
    assert e_egnn.is_batched_energy is False and e_egnn.n_real_particles == 2
    e_egnn.reset_batch(b2)
    assert get_or_create_egnn_energy(b2, egnn_ff=ff) is get_or_create_egnn_energy(b1, egnn_ff=ff)

    # load_weights invalidates held JIT evaluator + max_disp clamping + mixed dtype + relax non-aliasing
    ff_w = EGNNForceField(num_layers=2, hidden_dim=16, n_particles=8, load_default_weights=False)
    x8, z8, am8, mm8 = (
        Tensor.randn(2, 8, 3).realize(),
        Tensor.full((2, 8), 6.0, dtype=dtypes.float32).realize(),
        Tensor.ones(2, 8, 1, dtype=dtypes.float32).realize(),
        Tensor.ones(2, dtype=dtypes.float32).realize(),
    )
    held = ff_w.get_jit_evaluator()
    u_pre = held(x8, z8, am8, mm8)[0].numpy().copy()
    for p in nn.state.get_parameters(ff_w):
        p.assign(p + 0.25).realize()
    ckpt = tmp_path / "perturbed.npz"
    ff_w.save_weights(ckpt)
    for p in nn.state.get_parameters(ff_w):
        p.assign(p - 0.25).realize()
    ff_w.load_weights(ckpt)
    assert not np.allclose(held(x8, z8, am8, mm8)[0].numpy(), u_pre, atol=1e-4)
    assert (
        float(
            np.linalg.norm(
                ff_w.get_jit_relaxation_evaluator(relax_steps=1, lr=10.0, max_disp=0.01)(x8, z8, am8, mm8)[0].numpy()
                - x8.numpy(),
                axis=-1,
            ).max()
        )
        <= 0.01 + 1e-5
    )
    with pytest.raises(ValueError, match="relax_steps"):
        ff_w.get_jit_relaxation_evaluator(relax_steps=-1)

    # Bijectors/prior edge regressions (flat inverse, single-atom CompositeFlow, copy, boundary penalty)
    b2c = Base2CartesianFlow(n_atoms=4, n_layers=2, hidden_dim=16)
    z_in = Tensor.randn(3, b2c.dim).realize()
    c3, aux_w, ldf = b2c.forward_with_aux(z_in)
    zf, ldi = b2c.inverse(Tensor.cat(c3, aux_w.unsqueeze(-1), dim=-1).reshape(3, 16))
    np.testing.assert_allclose((ldf + ldi).numpy(), 0.0, atol=1e-4)
    assert np.isclose(
        float(
            compute_torsion_boundary_penalty(
                Tensor([[math.pi + 0.5, -math.pi - 0.5, 0.0], [0.0, 0.0, 0.0]], dtype=dtypes.float32)
            ).numpy()
        ),
        0.25,
        rtol=1e-5,
    )
    z_copy = copy.copy(ZMatrixBijector(n_atoms=5))
    assert z_copy.inverse(
        z_copy.forward(bonds=Tensor([1.5] * 4), angles=Tensor([1.9] * 3), torsions=Tensor([0.5, -0.5]))[0]
    )[0]["torsions"].shape == (2,)
    assert (
        CDFTBaseDistribution(rho_z=np.array([0.0] * 63 + [1.0]), l_z=12.5, box_size_xy=(10.0, 10.0), n_particles=4)
        .sample(256)
        .numpy()[..., 2]
        .max()
        <= 12.5 + 1e-6
    )


@pytest.mark.gpu
def test_nv_gpfifo_memory_barrier_and_gpu_burst(monkeypatch: pytest.MonkeyPatch) -> None:
    """NVCommandQueue._submit_to_gpfifo emits System.memory_barrier() before gpput/MMIO and queued EGNN bursts finish cleanly."""

    class _RecArr:
        def __init__(self, name: str, trace: list[str]) -> None:
            self._name, self._data, self._trace = name, {}, trace

        def __getitem__(self, i: int) -> object:
            return self._data.get(i, 0)

        def __setitem__(self, i: int | slice, v: object) -> None:
            self._trace.append(f"write:{self._name}")
            self._data[i] = v

    trace: list[str] = []
    dev = SimpleNamespace(
        cmdq_allocator=SimpleNamespace(alloc=lambda *_a, **_kw: 0x1000),
        cmdq_page=SimpleNamespace(va_addr=0x1000),
        cmdq=_RecArr("cmdq", trace),
        gpu_mmio=_RecArr("gpu_mmio", trace),
    )
    gf = SimpleNamespace(
        ring=_RecArr("gpfifo.ring", trace),
        gpput=_RecArr("gpfifo.gpput", trace),
        put_value=0,
        entries_count=16,
        token=0xABCD,
    )
    monkeypatch.setattr(System, "memory_barrier", lambda: trace.append("memory_barrier"))
    q = NVCommandQueue()
    q.binded_device = None
    q._q = [1, 2, 3, 4]
    q._submit_to_gpfifo(dev, gf)
    r_i, g_i, m_i = trace.index("write:gpfifo.ring"), trace.index("write:gpfifo.gpput"), trace.index("write:gpu_mmio")
    assert any(r_i < i < g_i for i, e in enumerate(trace) if e == "memory_barrier")
    assert any(g_i < i < m_i for i, e in enumerate(trace) if e == "memory_barrier")
    assert NVCommandQueue._submit_to_gpfifo is (
        dens_city_pkg._patch_tinygrad_nv_gpfifo_barrier() or NVCommandQueue._submit_to_gpfifo
    )

    d = Device[Device.DEFAULT]
    egnn = EGNNForceField(load_default_weights=True)
    xp = Tensor(np.random.default_rng(0).normal(0, 1.5, (16, 128, 3)).astype(np.float32))
    zp, mp, mm = (
        Tensor.full((16, 128), 6.0, dtype=dtypes.float32),
        Tensor.ones(16, 128, 1, dtype=dtypes.float32),
        Tensor.ones(16, dtype=dtypes.float32),
    )
    for i in range(6):
        u_t, _ = egnn.compute_energy_and_forces(xp, zp, mp, mm)
        for p in nn.state.get_parameters(egnn):
            p.grad = None
        if i % 3 == 2:
            d.synchronize()
    assert u_t.shape == (16,) and np.all(np.isfinite(u_t.numpy()))


def _run_gpu_worker_smoke(worker_kind: str) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    import dens_city.runtime_helpers as runtime_helpers
    from dens_city.cdft import TinyCDFT

    def _task() -> dict[str, Any]:
        try:
            if worker_kind == "cdft":
                water = MaterialLoader.load_material("water")
                solver = TinyCDFT(material=water, n_grid=64, learning_rate=0.02)
                res = solver.solve(steps=15, verbose=False)
                return {"final_loss": float(res["final_loss"]), "wall_pressure_bar": float(res["wall_pressure_bar"])}
            egnn = EGNNForceField(load_default_weights=True)
            xp = Tensor(np.random.default_rng(1).normal(0, 1.5, (4, 128, 3)).astype(np.float32))
            zp = Tensor.full((4, 128), 6.0, dtype=dtypes.float32)
            mp = Tensor.ones(4, 128, 1, dtype=dtypes.float32)
            mm = Tensor.ones(4, dtype=dtypes.float32)
            u_t, f_t = egnn.compute_energy_and_forces(xp, zp, mp, mm)
            for p in nn.state.get_parameters(egnn):
                p.grad = None
            return {
                "u_finite": bool(np.all(np.isfinite(u_t.numpy()))),
                "f_finite": bool(np.all(np.isfinite(f_t.numpy()))),
            }
        finally:
            runtime_helpers.close_gpu_worker_sqlite()

    with ThreadPoolExecutor(max_workers=1, initializer=runtime_helpers.init_gpu_worker_sqlite) as ex:
        return ex.submit(_task).result(timeout=60.0)


@pytest.mark.gpu
@pytest.mark.parametrize("worker_kind", ["cdft", "egnn"])
def test_gpu_worker_init_preserves_tls_db_connection(worker_kind: str) -> None:
    """Reloading dens_city.boltzmann and dens_city.cdft must not clobber tinygrad.helpers.db_connection TLS isolation."""
    import importlib

    import tinygrad.helpers

    import dens_city.boltzmann as boltzmann_mod
    import dens_city.cdft as cdft_mod
    import dens_city.runtime_helpers as runtime_helpers

    importlib.reload(boltzmann_mod)
    importlib.reload(cdft_mod)
    assert isinstance(tinygrad.helpers.db_connection, runtime_helpers._ThreadLocalTinygradDBConnection)
    metrics = _run_gpu_worker_smoke(worker_kind)
    if worker_kind == "cdft":
        assert math.isfinite(metrics["final_loss"]) and math.isfinite(metrics["wall_pressure_bar"])
    else:
        assert metrics["u_finite"] is True and metrics["f_finite"] is True
