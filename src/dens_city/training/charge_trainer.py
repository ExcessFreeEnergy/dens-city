"""
Pure Quantum-Charge EGNN Trainer (Zero Experimental Delta G_solv Supervision).

Optimizes EGNNForceField.charge_mlp (and trunk in Phase 2) strictly against quantum
AM1-BCC atomic partial charges q_ref and 3D molecular dipoles mu_ref = sum q_ref * x_i
with exact formal charge conservation. Experimental solvation free energies are NEVER
accessed during training or evaluation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
from tinygrad import Context, Tensor, TinyJit, dtypes, nn
from tinygrad.helpers import colored

from dens_city.boltzmann.egnn import EGNNForceField
from dens_city.cdft.generalized_born import GeneralizedBornSolvation
from dens_city.training.dataset import (
    ChargeTrainingConfig,
    ContiguousPackedDataset,
    SolvationDatasetProvider,
    pack_training_dataset,
)
from dens_city.utils.mol2 import MaterialLoader


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    mae: float
    max_delta_q: float
    elapsed_s: float


def readout_charges_from_hidden(
    ff: EGNNForceField,
    h: Tensor,
    sf: Tensor,
    mask: Tensor,
    base_charges: Tensor,
    total_charges: Tensor,
    max_dq: float,
) -> Tuple[Tensor, Tensor]:
    """Compute conserved partial charges q_pred and perturbations delta_q from cached trunk embeddings."""
    B, N, _ = h.shape
    node_inputs = Tensor.cat(h, sf, dim=-1)
    delta_q = max_dq * (node_inputs.sequential(ff.charge_mlp) / max_dq).tanh() * mask
    q_raw = (base_charges.reshape(B, N, 1) + delta_q) * mask
    num_real = mask.sum(axis=1, keepdim=True).maximum(1.0)
    q_pred = ((q_raw - (q_raw.sum(axis=1, keepdim=True) - total_charges) / num_real) * mask).reshape(B, N)
    return q_pred, delta_q.reshape(B, N)


def compute_charge_loss(
    coords: Tensor,
    q_pred: Tensor,
    q_ref: Tensor,
    delta_q: Tensor,
    mask: Tensor,
    config: ChargeTrainingConfig,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute Huber atomic partial charge loss + 3D dipole loss + L2 delta_q regularization."""
    B, N = q_pred.shape
    m2 = mask.reshape(B, N)
    m3 = mask.reshape(B, N, 1)
    num_atoms = m2.sum().maximum(1.0)
    num_mols = (m2.sum(axis=1) > 0.0).cast(dtypes.float32).sum().maximum(1.0)

    q_err = (q_pred - q_ref) * m2
    abs_err = q_err.abs()
    d = config.huber_delta
    huber_q = ((abs_err <= d).where(0.5 * q_err * q_err, d * (abs_err - 0.5 * d)) * m2).sum() / num_atoms

    # Molecular 3D dipole vector residual in e * Å
    mu_pred = (q_pred.reshape(B, N, 1) * coords * m3).sum(axis=1)
    mu_ref = (q_ref.reshape(B, N, 1) * coords * m3).sum(axis=1)
    dip_loss = ((mu_pred - mu_ref) ** 2).sum() / num_mols

    l2 = config.lambda_l2 * (delta_q * delta_q * m2).sum() / num_atoms
    total_loss = huber_q + config.lambda_dipole * dip_loss + l2
    return total_loss.reshape(()), abs_err.sum() / num_atoms, (delta_q * m2).abs().max()


def cosine_lr_schedule(epoch: int, config: ChargeTrainingConfig) -> Tuple[int, float, float]:
    """Return (phase, lr_head, lr_trunk) for a 1-based training epoch."""
    if epoch <= config.warmup_epochs:
        p = (epoch - 1) / max(1, config.warmup_epochs)
        return 1, config.lr_min + 0.5 * (config.lr_head - config.lr_min) * (1.0 + math.cos(math.pi * p)), 0.0
    p = (epoch - 1 - config.warmup_epochs) / max(1, config.epochs - config.warmup_epochs)
    return (
        2,
        config.lr_min + 0.5 * (config.lr_head * 0.4 - config.lr_min) * (1.0 + math.cos(math.pi * p)),
        config.lr_min + 0.5 * (config.lr_trunk - config.lr_min) * (1.0 + math.cos(math.pi * p)),
    )


class QuantumChargeTrainer:
    """Two-phase static-shape @TinyJit trainer optimizing EGNN purely on quantum charges & dipoles."""

    def __init__(self, config: Optional[ChargeTrainingConfig] = None) -> None:
        self.config = config or ChargeTrainingConfig()
        self.loader = MaterialLoader()
        self.ff = EGNNForceField(
            num_layers=self.config.num_layers,
            hidden_dim=self.config.hidden_dim,
            n_particles=self.config.n_particles,
            load_default_weights=False,
        )
        self.gb = GeneralizedBornSolvation(dielectric_constant=78.4)

        self.head_params = nn.state.get_parameters(self.ff.charge_mlp)
        self.trunk_params = [p for lyr in [self.ff.embedding, *self.ff.layers] for p in nn.state.get_parameters(lyr)]
        self.opt_head = nn.optim.Adam(self.head_params, lr=self.config.lr_head)
        self.opt_trunk = nn.optim.Adam(self.trunk_params, lr=self.config.lr_trunk)
        self.opt_group = nn.optim.OptimizerGroup(self.opt_head, self.opt_trunk)

        B = self.config.batch_size
        self._ep_metrics_buf = Tensor.zeros(3, dtype=dtypes.float32)  # [sum_loss, sum_mae, max_dq]
        self._eval_idx_buf = Tensor(np.arange(B, dtype=np.int32))
        self._eval_out_buf = Tensor.zeros(2, B, dtype=dtypes.float32)  # [charge_mae, dipole_err]
        Tensor.realize(self._ep_metrics_buf, self._eval_idx_buf, self._eval_out_buf)

        self.dataset: Optional[ContiguousPackedDataset] = None
        self._jit_dataset_key: Optional[Tuple[int, int]] = None
        self._jit_step_p1 = TinyJit(Context(TRAINING=1)(self._step_p1_impl))
        self._jit_step_p2 = TinyJit(Context(TRAINING=1)(self._step_p2_impl))
        self._jit_eval_p1 = TinyJit(Context(TRAINING=0)(self._eval_p1_impl))
        self._jit_eval_p2 = TinyJit(Context(TRAINING=0)(self._eval_p2_impl))

    def _reset_jits_if_dataset_changed(self, ds: ContiguousPackedDataset) -> None:
        key = (ds.total_padded_molecules, ds.num_real_molecules)
        if self._jit_dataset_key is not None and self._jit_dataset_key != key:
            for j in (self._jit_step_p1, self._jit_step_p2, self._jit_eval_p1, self._jit_eval_p2):
                j.reset()
        self._jit_dataset_key = key

    def load_static_dataset(
        self, dataset_provider: Optional[SolvationDatasetProvider] = None
    ) -> ContiguousPackedDataset:
        """Load and pack molecular dataset into static contiguous device tensors."""
        ds = pack_training_dataset(self.config, self.ff, self.gb, self.loader, dataset_provider=dataset_provider)
        self._reset_jits_if_dataset_changed(ds)
        self.dataset = ds
        return ds

    def _record_step_metrics(self, loss: Tensor, mae: Tensor, max_dq: Tensor, opt: Any) -> None:
        loss.backward()
        updated = Tensor.cat(
            self._ep_metrics_buf[:2] + Tensor.cat(loss.detach().reshape(1), mae.detach().reshape(1), dim=0),
            self._ep_metrics_buf[2:3].maximum(max_dq.detach().reshape(1)),
            dim=0,
        )
        Tensor.realize(self._ep_metrics_buf.assign(updated), *opt.schedule_step())

    def _step_p1_impl(
        self,
        coords: Tensor,
        mask: Tensor,
        bq: Tensor,
        rq: Tensor,
        tq: Tensor,
        sf: Tensor,
        cached_h: Tensor,
    ) -> None:
        self.opt_head.zero_grad()
        idx = Tensor.randint(
            self.config.batch_size,
            high=self.dataset.num_real_molecules if self.dataset is not None else coords.shape[0],
        )
        q_pred, delta_q = readout_charges_from_hidden(
            self.ff, cached_h[idx], sf[idx], mask[idx], bq[idx], tq[idx], self.config.max_delta_q
        )
        loss, mae, max_dq = compute_charge_loss(coords[idx], q_pred, rq[idx], delta_q, mask[idx], self.config)
        self._record_step_metrics(loss, mae, max_dq, self.opt_head)

    def _step_p2_impl(
        self, coords: Tensor, z: Tensor, mask: Tensor, bq: Tensor, rq: Tensor, tq: Tensor, sf: Tensor
    ) -> None:
        self.opt_group.zero_grad()
        B, N = self.config.batch_size, self.config.n_particles
        idx = Tensor.randint(B, high=self.dataset.num_real_molecules if self.dataset is not None else coords.shape[0])
        c, z_b, m, bq_b = coords[idx], z[idx], mask[idx], bq[idx]
        q_pred = self.ff.predict_charges(
            x=c,
            atomic_numbers=z_b,
            atom_mask=m,
            total_charge=tq[idx],
            base_charges=bq_b,
            solvent_features=sf[idx],
            detach_trunk=False,
            return_global=False,
        )
        delta_q = (q_pred - bq_b) * m.reshape(B, N)
        loss, mae, max_dq = compute_charge_loss(c, q_pred, rq[idx], delta_q, m, self.config)
        self._record_step_metrics(loss, mae, max_dq, self.opt_group)

    def _finalize_eval(self, coords: Tensor, q_pred: Tensor, rq_b: Tensor, m: Tensor) -> None:
        B, N = q_pred.shape
        m2 = m.reshape(B, N)
        m3 = m.reshape(B, N, 1)
        q_mae = ((q_pred - rq_b).abs() * m2).sum(axis=1) / m2.sum(axis=1).maximum(1.0)
        mu_pred = (q_pred.reshape(B, N, 1) * coords * m3).sum(axis=1)
        mu_ref = (rq_b.reshape(B, N, 1) * coords * m3).sum(axis=1)
        mu_err = ((mu_pred - mu_ref) ** 2).sum(axis=1).maximum(1e-12).sqrt() * 4.8032  # Debye
        Tensor.realize(self._eval_out_buf.assign(Tensor.stack(q_mae, mu_err)))

    def _eval_p1_impl(
        self, coords: Tensor, mask: Tensor, bq: Tensor, rq: Tensor, tq: Tensor, sf: Tensor, cached_h: Tensor
    ) -> None:
        idx = self._eval_idx_buf
        q_pred, _ = readout_charges_from_hidden(
            self.ff, cached_h[idx], sf[idx], mask[idx], bq[idx], tq[idx], self.config.max_delta_q
        )
        self._finalize_eval(coords[idx], q_pred, rq[idx], mask[idx])

    def _eval_p2_impl(
        self, coords: Tensor, z: Tensor, mask: Tensor, bq: Tensor, rq: Tensor, tq: Tensor, sf: Tensor
    ) -> None:
        idx = self._eval_idx_buf
        q_pred = self.ff.predict_charges(
            x=coords[idx],
            atomic_numbers=z[idx],
            atom_mask=mask[idx],
            total_charge=tq[idx],
            base_charges=bq[idx],
            solvent_features=sf[idx],
            detach_trunk=True,
            return_global=False,
        )
        self._finalize_eval(coords[idx], q_pred, rq[idx], mask[idx])

    def train_epoch(self, epoch: int) -> EpochMetrics:
        if self.dataset is None or self.dataset.num_real_molecules == 0:
            raise RuntimeError("QuantumChargeTrainer.train_epoch requires a loaded non-empty dataset.")
        ds, cfg = self.dataset, self.config
        phase, lr_h, lr_t = cosine_lr_schedule(epoch, cfg)
        self.opt_head.lr.assign(Tensor(lr_h, dtype=dtypes.float32)).realize()
        if phase == 2:
            self.opt_trunk.lr.assign(Tensor(lr_t, dtype=dtypes.float32)).realize()
        self._ep_metrics_buf.assign(Tensor.zeros(3, dtype=dtypes.float32)).realize()
        t0, steps = time.perf_counter(), max(1, (ds.num_real_molecules + cfg.batch_size - 1) // cfg.batch_size)
        for _ in range(steps):
            if phase == 1:
                self._jit_step_p1(
                    ds.coords,
                    ds.atom_mask,
                    ds.base_charges,
                    ds.ref_charges,
                    ds.total_charges,
                    ds.solvent_features,
                    ds.cached_h,
                )
            else:
                self._jit_step_p2(
                    ds.coords,
                    ds.atomic_numbers,
                    ds.atom_mask,
                    ds.base_charges,
                    ds.ref_charges,
                    ds.total_charges,
                    ds.solvent_features,
                )
        s_loss, s_mae, max_dq = self._ep_metrics_buf.numpy().tolist()
        return EpochMetrics(float(s_loss / steps), float(s_mae / steps), float(max_dq), time.perf_counter() - t0)

    def evaluate(self, phase: int = 2) -> Tuple[float, float]:
        """Evaluate dataset-wide atomic partial charge MAE [e] and molecular dipole RMSE [Debye]."""
        if self.dataset is None or self.dataset.num_real_molecules == 0:
            raise RuntimeError("QuantumChargeTrainer.evaluate requires a loaded non-empty dataset.")
        ds, B, q_maes, mu_errs = self.dataset, self.config.batch_size, [], []
        for start in range(0, ds.total_padded_molecules, B):
            self._eval_idx_buf.assign(Tensor(np.arange(start, start + B, dtype=np.int32))).realize()
            if phase == 1:
                self._jit_eval_p1(
                    ds.coords,
                    ds.atom_mask,
                    ds.base_charges,
                    ds.ref_charges,
                    ds.total_charges,
                    ds.solvent_features,
                    ds.cached_h,
                )
            else:
                self._jit_eval_p2(
                    ds.coords,
                    ds.atomic_numbers,
                    ds.atom_mask,
                    ds.base_charges,
                    ds.ref_charges,
                    ds.total_charges,
                    ds.solvent_features,
                )
            if (n_valid := min(B, ds.num_real_molecules - start)) > 0:
                out_np = self._eval_out_buf.numpy()
                q_maes.append(out_np[0, :n_valid])
                mu_errs.append(out_np[1, :n_valid])
        q_all = np.concatenate(q_maes)
        mu_all = np.concatenate(mu_errs)
        return float(np.mean(q_all)), float(np.sqrt(np.mean(mu_all**2)))

    def train(self, verbose: bool = True, dataset_provider: Optional[SolvationDatasetProvider] = None) -> Path:
        if self.dataset is None or dataset_provider is not None:
            self.load_static_dataset(dataset_provider=dataset_provider)
        best_q_mae = float("inf")
        out_path = Path(self.config.weights_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        for ep in range(1, self.config.epochs + 1):
            m = self.train_epoch(ep)
            if ep == 1 or ep % max(1, self.config.epochs // 10) == 0 or ep == self.config.epochs:
                q_mae, mu_rmse = self.evaluate(phase=1 if ep <= self.config.warmup_epochs else 2)
                if q_mae < best_q_mae:
                    best_q_mae = q_mae
                    self.ff.save_weights(str(out_path))
                if verbose:
                    print(
                        colored(
                            f"Epoch {ep:4d}/{self.config.epochs} | loss={m.loss:.5f} | q_MAE={q_mae:.4f} e | "
                            f"dip_RMSE={mu_rmse:.3f} D | max_dq={m.max_delta_q:.3f} | {m.elapsed_s:.2f}s",
                            "cyan",
                        )
                    )
        if not out_path.exists():
            self.ff.save_weights(str(out_path))
        return out_path


def run_train_charges(config: Optional[ChargeTrainingConfig] = None, verbose: bool = True) -> Path:
    trainer = QuantumChargeTrainer(config=config)
    return trainer.train(verbose=verbose)
