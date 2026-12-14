"""
End-to-End Differentiable Quantum Charge Trainer.
Optimizes EGNN dynamic charge, nonpolar cavitation, and cooperative readouts
against experimental solvation free energies via @TinyJit static-buffer stages.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from tinygrad import Context, GlobalCounters, Tensor, TinyJit, dtypes, nn
from tinygrad.helpers import colored

from dens_city.boltzmann.egnn import EGNNForceField
from dens_city.cdft.generalized_born import GeneralizedBornSolvation
from dens_city.training.dataset import (
    ChargeTrainingConfig,
    ContiguousPackedDataset,
    SolvationDatasetProvider,
    pack_training_dataset,
)
from dens_city.training.krr import extract_atom_counts, fit_krr_model, save_krr_checkpoint
from dens_city.utils.mol2 import MaterialLoader


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    mae: float
    max_delta_q: float
    elapsed_s: float


def readout_from_hidden(
    ff: EGNNForceField,
    h: Tensor,
    sf: Tensor,
    mask: Tensor,
    base_charges: Tensor,
    total_charges: Tensor,
    max_dq: float,
    max_vdw: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute Phase 1 triple-head readouts from cached EGNN node embeddings."""
    B, N, _ = h.shape
    node_inputs = Tensor.cat(h, sf, dim=-1)
    delta_q = max_dq * (node_inputs.sequential(ff.charge_mlp) / max_dq).tanh() * mask
    q_raw = (base_charges.reshape(B, N, 1) + delta_q) * mask
    num_real = mask.sum(axis=1, keepdim=True).maximum(1.0)
    q_pred = ((q_raw - (q_raw.sum(axis=1, keepdim=True) - total_charges) / num_real) * mask).reshape(B, N)

    delta_vdw_atomic = max_vdw * (node_inputs.sequential(ff.vdw_mlp) / max_vdw).tanh() * mask
    num_nodes = num_real.reshape(B, 1)
    mean_pool = (h * mask).sum(axis=1) / num_nodes
    max_pool = (mask > 0.0).where(h, -1e4).max(axis=1)
    h_diff = (h - mean_pool.reshape(B, 1, ff.hidden_dim)) * mask
    std_pool = ((h_diff * h_diff).sum(axis=1) / num_nodes + 1e-6).sqrt()
    delta_coop_raw = Tensor.cat(mean_pool, max_pool, std_pool, dim=-1).sequential(ff.global_mlp).reshape(B)
    delta_g_coop = ff.max_delta_global * (delta_coop_raw / ff.max_delta_global).tanh()
    return q_pred, delta_q, delta_vdw_atomic.sum(axis=(1, 2)) + delta_g_coop, delta_vdw_atomic, delta_g_coop


def compute_solvation_loss(
    gb: GeneralizedBornSolvation,
    coords: Tensor,
    q_pred: Tensor,
    delta_q: Tensor,
    delta_vdw_mol: Tensor,
    delta_vdw_atomic: Tensor,
    delta_g_coop: Tensor,
    z: Tensor,
    mask: Tensor,
    vdw: Tensor,
    expt: Tensor,
    config: ChargeTrainingConfig,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute Huber solvation free-energy loss + L2 charge/vdw/coop regularization."""
    dg_gb = gb.compute_solvation_free_energy(coords, q_pred, z, mask, dielectric_constant=config.dielectric_constant)
    valid_mol = (mask.sum(axis=(1, 2)) > 0).cast(dtypes.float32)
    num_valid, num_atoms = valid_mol.sum().maximum(1.0), mask.sum().maximum(1.0)
    err = ((vdw + delta_vdw_mol + dg_gb) - expt) * valid_mol
    abs_err = err.abs() * valid_mol
    d = config.huber_delta
    huber = ((abs_err <= d).where(0.5 * err * err, d * (abs_err - 0.5 * d)) * valid_mol).sum() / num_valid
    l2 = (
        config.lambda_l2 * (delta_q * delta_q).sum() + config.lambda_vdw * (delta_vdw_atomic * delta_vdw_atomic).sum()
    ) / num_atoms + config.lambda_global * (delta_g_coop * delta_g_coop).sum() / num_valid
    return (huber + l2).reshape(()), abs_err.sum() / num_valid, delta_q.abs().max()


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
    """Two-phase static-shape @TinyJit trainer and analytical KRR head fitter."""

    def __init__(self, config: Optional[ChargeTrainingConfig] = None) -> None:
        self.config = config or ChargeTrainingConfig()
        self.loader = MaterialLoader()
        self.ff = EGNNForceField(
            num_layers=self.config.num_layers,
            hidden_dim=self.config.hidden_dim,
            n_particles=self.config.n_particles,
            load_default_weights=False,
        )
        self.gb = GeneralizedBornSolvation(dielectric_constant=self.config.dielectric_constant)

        self.head_params = (
            nn.state.get_parameters(self.ff.charge_mlp)
            + nn.state.get_parameters(self.ff.vdw_mlp)
            + nn.state.get_parameters(self.ff.global_mlp)
        )
        self.trunk_params = [p for lyr in [self.ff.embedding, *self.ff.layers] for p in nn.state.get_parameters(lyr)]
        self.opt_head = nn.optim.Adam(self.head_params, lr=self.config.lr_head)
        self.opt_trunk = nn.optim.Adam(self.trunk_params, lr=self.config.lr_trunk)
        self.opt_group = nn.optim.OptimizerGroup(self.opt_head, self.opt_trunk)

        B, H = self.config.batch_size, self.config.hidden_dim
        self._ep_metrics_buf = Tensor.zeros(3, dtype=dtypes.float32)  # [sum_loss, sum_mae, max_dq]
        self._eval_idx_buf = Tensor(np.arange(B, dtype=np.int32))
        self._eval_out_buf = Tensor.zeros(2, B, dtype=dtypes.float32)  # [err, dg_calc]
        self._krr_gf_buf = Tensor.zeros(B, 3 * H, dtype=dtypes.float32)
        self._krr_gb_buf = Tensor.zeros(B, dtype=dtypes.float32)
        self._krr_pred_buf = Tensor.zeros(B, dtype=dtypes.float32)
        Tensor.realize(
            self._ep_metrics_buf,
            self._eval_idx_buf,
            self._eval_out_buf,
            self._krr_gf_buf,
            self._krr_gb_buf,
            self._krr_pred_buf,
        )

        self.dataset: Optional[ContiguousPackedDataset] = None
        self._jit_dataset_key: Optional[Tuple[int, int]] = None
        self._jit_step_p1 = TinyJit(Context(TRAINING=1)(self._step_p1_impl))
        self._jit_step_p2 = TinyJit(Context(TRAINING=1)(self._step_p2_impl))
        self._jit_eval_p1 = TinyJit(Context(TRAINING=0)(self._eval_p1_impl))
        self._jit_eval_p2 = TinyJit(Context(TRAINING=0)(self._eval_p2_impl))
        self._jit_krr_feats = TinyJit(Context(TRAINING=0)(self._krr_feats_impl))

    def _reset_jits_if_dataset_changed(self, ds: ContiguousPackedDataset) -> None:
        key = (ds.total_padded_molecules, ds.num_real_molecules)
        if self._jit_dataset_key is not None and self._jit_dataset_key != key:
            for j in (self._jit_step_p1, self._jit_step_p2, self._jit_eval_p1, self._jit_eval_p2, self._jit_krr_feats):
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
        z: Tensor,
        mask: Tensor,
        bq: Tensor,
        tq: Tensor,
        vdw: Tensor,
        expt: Tensor,
        sf: Tensor,
        cached_h: Tensor,
    ) -> None:
        self.opt_head.zero_grad()
        idx = Tensor.randint(
            self.config.batch_size,
            high=self.dataset.num_real_molecules if self.dataset is not None else coords.shape[0],
        )
        q_pred, delta_q, dv_mol, dv_atom, dg_coop = readout_from_hidden(
            self.ff,
            cached_h[idx],
            sf[idx],
            mask[idx],
            bq[idx],
            tq[idx],
            self.config.max_delta_q,
            self.config.max_delta_vdw,
        )
        loss, mae, max_dq = compute_solvation_loss(
            self.gb,
            coords[idx],
            q_pred,
            delta_q,
            dv_mol,
            dv_atom,
            dg_coop,
            z[idx],
            mask[idx],
            vdw[idx],
            expt[idx],
            self.config,
        )
        self._record_step_metrics(loss, mae, max_dq, self.opt_head)

    def _step_p2_impl(
        self, coords: Tensor, z: Tensor, mask: Tensor, bq: Tensor, tq: Tensor, vdw: Tensor, expt: Tensor, sf: Tensor
    ) -> None:
        self.opt_group.zero_grad()
        B, N = self.config.batch_size, self.config.n_particles
        idx = Tensor.randint(B, high=self.dataset.num_real_molecules if self.dataset is not None else coords.shape[0])
        c, z_b, m, bq_b = coords[idx], z[idx], mask[idx], bq[idx]
        q_pred, dv_mol, dv_atom, dg_coop, _ = self.ff.compute_solvation_readouts(
            x=c,
            atomic_numbers=z_b,
            atom_mask=m,
            total_charge=tq[idx],
            base_charges=bq_b,
            solvent_features=sf[idx],
            detach_trunk=False,
            return_global=True,
        )
        delta_q = (q_pred - bq_b) * m.reshape(B, N)
        loss, mae, max_dq = compute_solvation_loss(
            self.gb, c, q_pred, delta_q, dv_mol, dv_atom, dg_coop, z_b, m, vdw[idx], expt[idx], self.config
        )
        self._record_step_metrics(loss, mae, max_dq, self.opt_group)

    def _finalize_eval(
        self, coords: Tensor, q_pred: Tensor, dv_mol: Tensor, z_b: Tensor, m: Tensor, v: Tensor, e: Tensor
    ) -> None:
        dg_calc = (
            v
            + dv_mol
            + self.gb.compute_solvation_free_energy(
                coords, q_pred, z_b, m, dielectric_constant=self.config.dielectric_constant
            )
        )
        err = (dg_calc - e) * (m.sum(axis=(1, 2)) > 0).cast(dtypes.float32)
        Tensor.realize(self._eval_out_buf.assign(Tensor.stack(err, dg_calc)))

    def _eval_p1_impl(
        self,
        coords: Tensor,
        z: Tensor,
        mask: Tensor,
        bq: Tensor,
        tq: Tensor,
        vdw: Tensor,
        expt: Tensor,
        sf: Tensor,
        cached_h: Tensor,
        idx: Tensor,
    ) -> None:
        c, z_b, m, bq_b, tq_b, v, e, sf_b, h = (
            coords[idx],
            z[idx],
            mask[idx],
            bq[idx],
            tq[idx],
            vdw[idx],
            expt[idx],
            sf[idx],
            cached_h[idx],
        )
        q_pred, _, dv_mol, _, _ = readout_from_hidden(
            self.ff, h, sf_b, m, bq_b, tq_b, self.config.max_delta_q, self.config.max_delta_vdw
        )
        self._finalize_eval(c, q_pred, dv_mol, z_b, m, v, e)

    def _eval_p2_impl(
        self,
        coords: Tensor,
        z: Tensor,
        mask: Tensor,
        bq: Tensor,
        tq: Tensor,
        vdw: Tensor,
        expt: Tensor,
        sf: Tensor,
        idx: Tensor,
    ) -> None:
        c, z_b, m, bq_b, tq_b, v, e, sf_b = (
            coords[idx],
            z[idx],
            mask[idx],
            bq[idx],
            tq[idx],
            vdw[idx],
            expt[idx],
            sf[idx],
        )
        q_pred, dv_mol, _ = self.ff.compute_solvation_readouts(
            x=c,
            atomic_numbers=z_b,
            atom_mask=m,
            total_charge=tq_b,
            base_charges=bq_b,
            solvent_features=sf_b,
            detach_trunk=True,
        )
        self._finalize_eval(c, q_pred, dv_mol, z_b, m, v, e)

    def _krr_feats_impl(
        self, coords: Tensor, z: Tensor, mask: Tensor, bq: Tensor, tq: Tensor, vdw: Tensor, sf: Tensor, idx: Tensor
    ) -> None:
        c, z_b, m, bq_b, tq_b, v, sf_b = coords[idx], z[idx], mask[idx], bq[idx], tq[idx], vdw[idx], sf[idx]
        q_pred, dv_mol, _, _, gf = self.ff.compute_solvation_readouts(
            x=c,
            atomic_numbers=z_b,
            atom_mask=m,
            total_charge=tq_b,
            base_charges=bq_b,
            solvent_features=sf_b,
            detach_trunk=True,
            return_global=True,
        )
        dg_gb = self.gb.compute_solvation_free_energy(
            c, q_pred, z_b, m, dielectric_constant=self.config.dielectric_constant
        )
        Tensor.realize(
            self._krr_gf_buf.assign(gf), self._krr_gb_buf.assign(dg_gb), self._krr_pred_buf.assign(v + dv_mol + dg_gb)
        )

    def run_epoch(
        self, phase: int, lr_head: float, lr_trunk: float = 0.0, steps_per_epoch: Optional[int] = None
    ) -> EpochMetrics:
        """Execute one full JIT-fused training epoch on self.dataset."""
        if self.dataset is None or self.dataset.num_real_molecules <= 0:
            raise RuntimeError("QuantumChargeTrainer.run_epoch requires a loaded non-empty ContiguousPackedDataset.")
        if phase not in (1, 2):
            raise ValueError(f"Training phase must be 1 or 2, got {phase}.")
        if phase == 1 and self.dataset.cached_h is None:
            raise ValueError("Phase 1 requires dataset.cached_h to be populated.")
        if phase == 2:
            self.dataset.cached_h = None

        steps = (
            steps_per_epoch
            if steps_per_epoch is not None
            else max(1, self.dataset.num_real_molecules // self.config.batch_size)
        )
        if steps <= 0:
            raise ValueError(f"steps_per_epoch must be > 0, got {steps}.")
        self._reset_jits_if_dataset_changed(self.dataset)

        Tensor.realize(
            self.opt_head.lr.assign(Tensor([lr_head], dtype=dtypes.float32, device=self.opt_head.device)),
            self.opt_trunk.lr.assign(Tensor([lr_trunk], dtype=dtypes.float32, device=self.opt_trunk.device)),
            self._ep_metrics_buf.assign(Tensor.zeros(3, dtype=dtypes.float32)),
        )
        ds = self.dataset
        t0 = time.perf_counter()
        with Context(TRAINING=1):
            for _ in range(steps):
                if phase == 1:
                    self._jit_step_p1(
                        ds.coords,
                        ds.atomic_numbers,
                        ds.atom_mask,
                        ds.base_charges,
                        ds.total_charges,
                        ds.vdw_energies,
                        ds.expt_energies,
                        ds.solvent_features,
                        ds.cached_h,
                    )
                else:
                    self._jit_step_p2(
                        ds.coords,
                        ds.atomic_numbers,
                        ds.atom_mask,
                        ds.base_charges,
                        ds.total_charges,
                        ds.vdw_energies,
                        ds.expt_energies,
                        ds.solvent_features,
                    )
        m = self._ep_metrics_buf.numpy()
        return EpochMetrics(float(m[0]) / steps, float(m[1]) / steps, float(m[2]), time.perf_counter() - t0)

    def evaluate(self) -> Tuple[float, float, float, Dict[str, float]]:
        """Evaluate MAE, RMSE, max error, and per-molecule predictions across 100% of self.dataset."""
        if self.dataset is None or self.dataset.num_real_molecules <= 0:
            raise RuntimeError("QuantumChargeTrainer.evaluate requires a loaded non-empty ContiguousPackedDataset.")
        ds, B, all_errors, preds = self.dataset, self.config.batch_size, [], {}
        self._reset_jits_if_dataset_changed(ds)

        for b_idx in range(ds.total_padded_molecules // B):
            start = b_idx * B
            self._eval_idx_buf.assign(Tensor(np.arange(start, start + B, dtype=np.int32))).realize()
            if ds.cached_h is not None:
                self._jit_eval_p1(
                    ds.coords,
                    ds.atomic_numbers,
                    ds.atom_mask,
                    ds.base_charges,
                    ds.total_charges,
                    ds.vdw_energies,
                    ds.expt_energies,
                    ds.solvent_features,
                    ds.cached_h,
                    self._eval_idx_buf,
                )
            else:
                self._jit_eval_p2(
                    ds.coords,
                    ds.atomic_numbers,
                    ds.atom_mask,
                    ds.base_charges,
                    ds.total_charges,
                    ds.vdw_energies,
                    ds.expt_energies,
                    ds.solvent_features,
                    self._eval_idx_buf,
                )
            out_np = self._eval_out_buf.numpy()
            n_valid = max(0, min(B, ds.num_real_molecules - start))
            for i in range(n_valid):
                all_errors.append(abs(float(out_np[0, i])))
                preds[ds.material_names[start + i]] = float(out_np[1, i])
        return (
            float(np.mean(all_errors)),
            float(np.sqrt(np.mean(np.square(all_errors)))),
            float(np.max(all_errors)),
            preds,
        )

    def fit_krr_head(
        self,
        sigma: float = 10.0,
        reg_lambda: float = 0.1,
        save_path: Optional[str] = None,
        solvent_descriptors: Optional[np.ndarray] = None,
        include_solvent_descriptors: Optional[bool] = None,
    ) -> Tuple[float, float, Dict[str, float]]:
        """Fit an analytical Delta-KRR residual head on top of the trained EGNN readouts."""
        use_solv = (
            solvent_descriptors is not None if include_solvent_descriptors is None else include_solvent_descriptors
        )
        if use_solv and solvent_descriptors is None:
            raise ValueError(
                "Explicit solvent_descriptors array must be provided when include_solvent_descriptors=True."
            )
        if self.dataset is None:
            self.load_static_dataset()
        if self.dataset is None or self.dataset.num_real_molecules <= 0:
            raise RuntimeError("QuantumChargeTrainer.fit_krr_head requires a loaded non-empty ContiguousPackedDataset.")
        ds, B, num_real = self.dataset, self.config.batch_size, self.dataset.num_real_molecules
        self._reset_jits_if_dataset_changed(ds)

        z_real = ds.atomic_numbers[:num_real].numpy()
        m_real = ds.atom_mask[:num_real].numpy().squeeze(-1)
        v_real = ds.vdw_energies[:num_real].numpy()
        e_real = ds.expt_energies[:num_real].numpy()
        counts = extract_atom_counts(z_real, m_real)

        pooled, base_calc, gb_vals = [], [], []
        for b_idx in range(ds.total_padded_molecules // B):
            start = b_idx * B
            self._eval_idx_buf.assign(Tensor(np.arange(start, start + B, dtype=np.int32))).realize()
            self._jit_krr_feats(
                ds.coords,
                ds.atomic_numbers,
                ds.atom_mask,
                ds.base_charges,
                ds.total_charges,
                ds.vdw_energies,
                ds.solvent_features,
                self._eval_idx_buf,
            )
            if (n_valid := max(0, min(B, num_real - start))) > 0:
                pooled.append(self._krr_gf_buf.numpy()[:n_valid])
                gb_vals.append(self._krr_gb_buf.numpy()[:n_valid])
                base_calc.append(self._krr_pred_buf.numpy()[:n_valid])

        names = ds.material_names[:num_real]
        phys_desc = np.concatenate([counts, np.concatenate(gb_vals).reshape(-1, 1), v_real.reshape(-1, 1)], axis=1)
        fit_res = fit_krr_model(
            np.concatenate(pooled),
            phys_desc,
            np.concatenate(base_calc),
            e_real,
            names,
            sigma=sigma,
            reg_lambda=reg_lambda,
            s_solv=np.asarray(solvent_descriptors, dtype=np.float32) if use_solv else None,
        )
        if save_path:
            save_krr_checkpoint(fit_res, save_path)
        return fit_res.mae_loo, fit_res.rmse_loo, {n: float(p) for n, p in zip(names, fit_res.y_loo_pred)}

    def train(self) -> Dict[str, float]:
        """Run the full two-phase static JIT training loop and save the best checkpoint."""
        GlobalCounters.reset()
        self.load_static_dataset()
        init_mae, _, _, _ = self.evaluate()
        best_mae = init_mae
        out_path = Path(self.config.weights_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        eval_interval = 25 if self.config.epochs >= 100 else 5

        for epoch in range(1, self.config.epochs + 1):
            phase, lr_head, lr_trunk = cosine_lr_schedule(epoch, self.config)
            metrics = self.run_epoch(phase=phase, lr_head=lr_head, lr_trunk=lr_trunk)
            if epoch % eval_interval == 0 or epoch == self.config.epochs or epoch == 1:
                val_mae, val_rmse, _, _ = self.evaluate()
                print(
                    colored(
                        f"  Epoch {epoch:4d}/{self.config.epochs:4d} (P{phase}) [{metrics.elapsed_s:5.2f}s] | Loss: {metrics.loss:7.4f} | MAE: {val_mae:6.3f} | RMSE: {val_rmse:6.3f} | Max |Δq|: {metrics.max_delta_q:6.4f}e",
                        "green" if val_mae < best_mae else "yellow",
                    )
                )
                if val_mae <= best_mae:
                    best_mae = val_mae
                    self.ff.save_weights(out_path)

        if out_path.exists():
            self.ff.load_weights(out_path)
            for j in (self._jit_step_p1, self._jit_step_p2, self._jit_eval_p1, self._jit_eval_p2, self._jit_krr_feats):
                j.reset()
        final_mae, final_rmse, _, _ = self.evaluate()
        return {
            "initial_mae": init_mae,
            "final_mae": final_mae,
            "final_rmse": final_rmse,
            "best_mae": best_mae,
            "checkpoint": str(out_path),
        }


def run_train_charges(
    epochs: int = 1000,
    lr: float = 8e-4,
    batch_size: int = 32,
    huber_delta: float = 2.5,
    lambda_l2: float = 0.02,
    lambda_vdw: float = 0.002,
    lambda_global: float = 0.0005,
    max_delta_vdw: float = 3.5,
    max_delta_global: float = 25.0,
    n_conformers: int = 8,
    weights_out: str = "data/checkpoints/egnn_charges_trained.npz",
) -> Dict[str, float]:
    """Convenience entry point for training dynamic quantum charges and cooperative solvation."""
    return QuantumChargeTrainer(
        config=ChargeTrainingConfig(
            epochs=epochs,
            lr_head=lr,
            batch_size=batch_size,
            huber_delta=huber_delta,
            lambda_l2=lambda_l2,
            lambda_vdw=lambda_vdw,
            lambda_global=lambda_global,
            max_delta_vdw=max_delta_vdw,
            max_delta_global=max_delta_global,
            n_conformers=n_conformers,
            weights_out=weights_out,
        )
    ).train()
