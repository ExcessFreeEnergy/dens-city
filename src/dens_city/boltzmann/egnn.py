"""
Equivariant Graph Neural Network (EGNN) Machine Learned Force Field (MLFF).
Predicts total potential energy U(x) with DFT-level accuracy and derives exact conservative
forces F = -grad_x U with strict E(n) invariance (N=128, F=128, L=7).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from tinygrad import Tensor, TinyJit, dtypes, nn

from dens_city.boltzmann import hydration as _hydration
from dens_city.runtime_helpers import (
    atomic_save_npz,
    clear_param_grads,
    ensure_jit_input,
    prepare_out_buf,
)

_logger = logging.getLogger(__name__)


def _make_mlp(
    in_dim: int, hidden_dim: int, out_dim: int = 1, *, zero_init: bool = False
) -> List[Callable[[Tensor], Tensor]]:
    last = nn.Linear(hidden_dim, out_dim)
    if zero_init:
        last.weight = Tensor.zeros(out_dim, hidden_dim, dtype=dtypes.float32)
        last.bias = Tensor.zeros(out_dim, dtype=dtypes.float32)
    return [nn.Linear(in_dim, hidden_dim), Tensor.silu, last]


def _tanh_squash(raw: Tensor, limit: float) -> Tensor:
    return limit * (raw / limit).tanh()


def _edge_cutoff_envelope(
    d_sq: Tensor,
    edge_mask: Tensor,
    r_cut: float,
    cutoff_mask: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Computes smooth cosine cutoff envelope and degree normalization."""
    r_ij = (d_sq + 1e-8).sqrt()
    if cutoff_mask is None:
        cutoff_mask = (r_ij < r_cut).cast(dtypes.float32)
    f_cut = cutoff_mask * 0.5 * ((r_ij * (math.pi / r_cut)).cos() + 1.0)
    return cutoff_mask, edge_mask * f_cut, (edge_mask * cutoff_mask).sum(axis=2).maximum(1.0)


def _expand_conformer(t: Tensor, B: int, s: int, trailing: Tuple[int, ...]) -> Tensor:
    """Broadcasts per-molecule or per-conformer tensors into flattened (B*s, *trailing) shape."""
    if len(t.shape) == len(trailing) + 2:
        return t.reshape(B * s, *trailing)
    if len(t.shape) == len(trailing):
        t = t.reshape(1, *trailing)
    if trailing == () and len(t.shape) == 1 and t.shape[0] == B:
        return t.reshape(B, 1).expand(B, s).reshape(B * s)
    if t.shape[0] == B * s:
        return t.reshape(B * s, *trailing)
    b_dim = 1 if t.shape[0] == 1 else B
    return t.reshape(b_dim, 1, *trailing).expand(B, s, *trailing).reshape(B * s, *trailing)


def _eval_node_mlp_aligned(mlp: List[Any], h: Tensor, sf: Tensor) -> Tensor:
    """Evaluates a (128+4)-wide MLP as aligned 128-wide + 4-wide matmuls for float4 vectorization."""
    B, N, h_dim = h.shape
    l0 = mlp[0]
    w_h, w_sf = l0.weight[:, :h_dim].contiguous(), l0.weight[:, h_dim:].contiguous()
    h2, sf2 = h.reshape(B * N, h_dim), sf.reshape(B * N, sf.shape[-1])
    out = h2.matmul(w_h.T) + sf2.matmul(w_sf.T)
    if l0.bias is not None:
        out = out + l0.bias
    hidden = mlp[1](out).contiguous()
    return hidden.sequential(mlp[2:]).reshape(B, N, -1)


def _validate_ensemble_env(
    dielectric_constant: Optional[Union[float, Tensor]],
    temperature_k: Optional[Union[float, Tensor]],
    *,
    validate_tensors: bool = True,
) -> Tuple[Union[float, Tensor], Union[float, Tensor]]:
    if dielectric_constant is None or isinstance(dielectric_constant, bool):
        raise ValueError("dielectric_constant must be explicitly provided as a positive finite float or Tensor")
    if isinstance(dielectric_constant, (int, float)):
        diel_f = float(dielectric_constant)
        if not math.isfinite(diel_f) or diel_f <= 0.0:
            raise ValueError(
                f"dielectric_constant must be explicitly provided as a positive float, got {dielectric_constant}"
            )
        diel_ok: Union[float, Tensor] = diel_f
    else:
        if dielectric_constant.numel() == 0:
            raise ValueError("dielectric_constant Tensor must contain only positive finite values")
        diel_ok = dielectric_constant
    if temperature_k is None or isinstance(temperature_k, bool):
        raise ValueError(
            f"temperature_k must be explicitly provided as a positive float or Tensor in Kelvin, got {temperature_k}"
        )
    if isinstance(temperature_k, Tensor):
        if temperature_k.numel() == 0:
            raise ValueError("temperature_k Tensor must contain only positive finite values")
        if validate_tensors:
            cond = (temperature_k > 0.0) & ((temperature_k - temperature_k) == 0.0)
            if isinstance(diel_ok, Tensor):
                d_cond = (diel_ok > 0.0) & ((diel_ok - diel_ok) == 0.0)
                ok_both = bool((d_cond.all() & cond.all()).item())
                if not ok_both:
                    raise ValueError(
                        "dielectric_constant and temperature_k Tensors must contain only positive finite values"
                    )
            elif not bool(cond.all().item()):
                raise ValueError("temperature_k Tensor must contain only positive finite values")
        return diel_ok, temperature_k
    if (
        validate_tensors
        and isinstance(diel_ok, Tensor)
        and not bool(((diel_ok > 0.0) & ((diel_ok - diel_ok) == 0.0)).all().item())
    ):
        raise ValueError("dielectric_constant Tensor must contain only positive finite values")
    temp_f = float(temperature_k)
    if not math.isfinite(temp_f) or temp_f <= 0.0:
        raise ValueError(
            f"temperature_k must be explicitly provided as a positive float in Kelvin, got {temperature_k}"
        )
    return diel_ok, temp_f


class EGNNLayer:
    """Single E(n)-invariant message passing layer with decomposed linear edge projections."""

    def __init__(self, hidden_dim: int = 128, r_cut: float = 5.0):
        self.hidden_dim, self.r_cut = hidden_dim, r_cut
        self.edge_hi = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_hj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_d = nn.Linear(1, hidden_dim, bias=False)
        self.edge_a = nn.Linear(1, hidden_dim, bias=True)
        self.edge_l2 = nn.Linear(hidden_dim, hidden_dim)
        self.node_mlp = _make_mlp(hidden_dim * 2, hidden_dim, hidden_dim)

    def __call__(
        self,
        h: Tensor,
        d_sq: Tensor,
        edge_mask: Tensor,
        atom_mask: Tensor,
        effective_edge_mask: Optional[Tensor] = None,
        deg_i: Optional[Tensor] = None,
    ) -> Tensor:
        B, N, F = h.shape
        e_hidden = (
            self.edge_hi(h).reshape(B, N, 1, F)
            + self.edge_hj(h).reshape(B, 1, N, F)
            + d_sq * self.edge_d.weight.reshape(1, 1, 1, F)
            + edge_mask * self.edge_a.weight.reshape(1, 1, 1, F)
            + self.edge_a.bias.reshape(1, 1, 1, F)
        ).silu()
        if effective_edge_mask is None or deg_i is None:
            _, effective_edge_mask, deg_i = _edge_cutoff_envelope(d_sq, edge_mask, self.r_cut)
        m_i = (self.edge_l2(e_hidden).silu() * effective_edge_mask).sum(axis=2) / deg_i
        return (h + Tensor.cat(h, m_i, dim=-1).sequential(self.node_mlp)) * atom_mask


class EGNNForceField:
    """7-layer Equivariant Graph Neural Network (EGNN) Potential Energy Surface & Force Field."""

    def __init__(
        self,
        num_layers: int = 7,
        hidden_dim: int = 128,
        max_atomic_number: int = 128,
        n_particles: int = 128,
        r_cut: float = 5.0,
        weights_path: Optional[str | Path] = None,
        load_default_weights: bool = True,
    ):
        self.num_layers, self.hidden_dim, self.max_atomic_number = num_layers, hidden_dim, max_atomic_number
        self.n_particles, self.r_cut = n_particles, r_cut

        self.embedding = nn.Linear(max_atomic_number, hidden_dim)
        self.layers = [EGNNLayer(hidden_dim=hidden_dim, r_cut=r_cut) for _ in range(num_layers)]
        self.readout_mlp = _make_mlp(hidden_dim, hidden_dim, 1)

        self.charge_in_dim, self.max_delta_q = hidden_dim + 4, 0.25
        self.charge_mlp = _make_mlp(self.charge_in_dim, hidden_dim, 1, zero_init=True)
        self.max_delta_vdw = 3.5
        self.vdw_mlp = _make_mlp(self.charge_in_dim, hidden_dim, 1, zero_init=True)
        self.global_in_dim, self.max_delta_global = hidden_dim * 3, 25.0
        self.global_mlp = _make_mlp(self.global_in_dim, hidden_dim, 1, zero_init=True)

        self.diag_zero = (
            (1.0 - Tensor.eye(n_particles, dtype=dtypes.float32)).reshape(1, n_particles, n_particles, 1).realize()
        )
        self._jit_by_shape: Dict[Tuple[Any, ...], TinyJit] = {}
        self._jit_evaluator: Optional[Callable[[Tensor, Tensor, Tensor, Tensor], Tuple[Tensor, Tensor]]] = None
        self._relax_runners: Dict[Tuple[int, int], Dict[str, Any]] = {}

        from dens_city.cdft.generalized_born import GeneralizedBornSolvation

        self.gb_solver = GeneralizedBornSolvation()
        if weights_path is not None:
            self.load_weights(weights_path)
        elif load_default_weights:
            ckpt = _hydration.find_default_egnn_checkpoint()
            if ckpt is not None:
                self.load_weights(ckpt)
            else:
                try:
                    hydrated = _hydration.ensure_egnn_checkpoint_and_data()
                    if hydrated.exists():
                        self.load_weights(hydrated)
                except Exception as exc:
                    _logger.warning("Failed to hydrate default EGNN checkpoint: %s", exc)

    def _get_diag_zero(self, N: int) -> Tensor:
        return (
            self.diag_zero[:, :N, :N, :]
            if N <= self.n_particles
            else (1.0 - Tensor.eye(N, dtype=dtypes.float32)).reshape(1, N, N, 1)
        )

    def load_weights(self, filepath: str | Path) -> None:
        """Loads model state from a .npz checkpoint and invalidates all cached JIT evaluators."""
        p = Path(filepath)
        if not p.exists():
            return
        with np.load(str(p)) as np_data:
            state_dict = {k: Tensor(np_data[k]) for k in np_data.files}
        model_dict = nn.state.get_state_dict(self)
        matched = {
            k: state_dict[k] for k, v in model_dict.items() if k in state_dict and state_dict[k].shape == v.shape
        }
        if matched:
            nn.state.load_state_dict(self, matched, strict=False, verbose=False)
            self._jit_evaluator = None
            self._jit_by_shape.clear()
            self._relax_runners.clear()

    def save_weights(self, filepath: str | Path) -> None:
        """Atomically saves model state to a .npz checkpoint."""
        atomic_save_npz(filepath, {k: v.numpy() for k, v in nn.state.get_state_dict(self).items()})

    def _prepare_inputs(
        self,
        x: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Optional[Tensor] = None,
        molecule_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Validates and broadcasts input dimensions to static (B, N, ...) shapes."""
        if len(x.shape) == 2:
            x = x.reshape(1, -1, 3)
        B, N, _ = x.shape
        if len(atomic_numbers.shape) in (1, 3):
            atomic_numbers = atomic_numbers.reshape(B, N)
        if atom_mask is None:
            atom_mask = (atomic_numbers > 0).cast(dtypes.float32).reshape(B, N, 1)
        elif len(atom_mask.shape) == 2:
            atom_mask = atom_mask.reshape(B, N, 1)
        if molecule_mask is None:
            molecule_mask = atom_mask[:, 0, 0].ones_like()
        elif len(molecule_mask.shape) == 2:
            molecule_mask = molecule_mask.reshape(B)
        edge_mask = atom_mask.reshape(B, N, 1, 1) * atom_mask.reshape(B, 1, N, 1) * self._get_diag_zero(N)
        return x, atomic_numbers, atom_mask, molecule_mask, edge_mask

    def _edge_geometry(self, x: Tensor, edge_mask: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        B, N, _ = x.shape
        diff = x.reshape(B, N, 1, 3) - x.reshape(B, 1, N, 3)
        d_sq = (diff * diff).sum(axis=-1, keepdim=True)
        cutoff_mask, effective_edge_mask, deg_i = _edge_cutoff_envelope(d_sq, edge_mask, self.r_cut)
        return d_sq, cutoff_mask, effective_edge_mask, deg_i

    def _forward_trunk(
        self,
        x: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Tensor,
        edge_mask: Tensor,
        collect_intermediates: bool = False,
    ) -> Tuple[Tensor, List[Tensor], Tensor, Tensor, Tensor, Tensor]:
        """Single source of truth for the L-layer EGNN trunk message-passing pass."""
        z_idx = atomic_numbers.cast(dtypes.int32).clip(0, self.max_atomic_number - 1)
        h_emb = self.embedding.weight.T[z_idx] + (self.embedding.bias if self.embedding.bias is not None else 0.0)
        h = h_emb * atom_mask
        d_sq, cutoff_mask, effective_edge_mask, deg_i = self._edge_geometry(x, edge_mask)
        h_list: List[Tensor] = []
        if collect_intermediates:
            Tensor.realize(h, d_sq, cutoff_mask, effective_edge_mask, deg_i)
            h_list.append(h)
        for layer in self.layers:
            h = layer(h, d_sq, edge_mask, atom_mask, effective_edge_mask=effective_edge_mask, deg_i=deg_i)
            if collect_intermediates:
                h = h.realize()
                h_list.append(h)
        return h, h_list, d_sq, cutoff_mask, effective_edge_mask, deg_i

    def _readout_energy(self, h: Tensor, atom_mask: Tensor, molecule_mask: Tensor) -> Tensor:
        B, N, H = h.shape
        e_atom = (h.reshape(B * N, H).sequential(self.readout_mlp).reshape(B, N) * atom_mask.reshape(B, N)).contiguous()
        return e_atom.sum(axis=1) * molecule_mask

    def _readout_charges(
        self,
        h: Tensor,
        sf: Tensor,
        atom_mask: Tensor,
        molecule_mask: Tensor,
        total_charge: Optional[Tensor | float],
        base_charges: Optional[Tensor],
        B: int,
        N: int,
    ) -> Tuple[Tensor, Tensor]:
        """Evaluates formally charge-conserved neural partial charges (q_masked, delta_q)."""
        delta_q = (
            _tanh_squash(_eval_node_mlp_aligned(self.charge_mlp, h, sf), self.max_delta_q) * atom_mask
        ).contiguous()
        q_raw = (base_charges.reshape(B, N, 1) + delta_q) * atom_mask if base_charges is not None else delta_q
        num_real = atom_mask.sum(axis=1, keepdim=True).maximum(1.0)
        if total_charge is None:
            q_target = num_real.zeros_like()
        elif isinstance(total_charge, (int, float)):
            q_target = num_real.zeros_like() + float(total_charge)
        else:
            q_target = total_charge.reshape(B, 1, 1).cast(dtypes.float32)
        q_shift = (q_raw.sum(axis=1, keepdim=True) - q_target) / num_real
        return ((q_raw - q_shift) * atom_mask).reshape(B, N) * molecule_mask.reshape(B, 1), delta_q

    def _decoupled_force_backward(
        self,
        x_prep: Tensor,
        h_list: List[Tensor],
        atom_mask: Tensor,
        molecule_mask: Tensor,
        edge_mask: Tensor,
        cutoff_mask: Tensor,
        deg_i: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Layer-by-layer decoupled reverse-mode autodiff for exact conservative forces."""
        B, N, _ = x_prep.shape
        h_final = h_list[-1].detach()
        h_final.requires_grad = True
        u_total = self._readout_energy(h_final, atom_mask, molecule_mask)
        [g] = u_total.sum().gradient(h_final)
        g = g.realize()

        f_total = Tensor.zeros(B, N, 3)
        for layer_idx in reversed(range(self.num_layers)):
            h_in, x_l = h_list[layer_idx].detach(), x_prep.detach()
            h_in.requires_grad = x_l.requires_grad = True
            diff_l = x_l.reshape(B, N, 1, 3) - x_l.reshape(B, 1, N, 3)
            d_sq_l = (diff_l * diff_l).sum(axis=-1, keepdim=True)
            _, eff_mask_l, _ = _edge_cutoff_envelope(d_sq_l, edge_mask, self.r_cut, cutoff_mask=cutoff_mask)
            h_out = self.layers[layer_idx](
                h_in, d_sq_l, edge_mask, atom_mask, effective_edge_mask=eff_mask_l, deg_i=deg_i
            )
            [g_prev, f_l] = (g * h_out).sum().gradient(h_in, x_l)
            f_total = f_total + f_l
            Tensor.realize(g_prev, f_total)
            g = g_prev
        return u_total, -f_total * atom_mask * molecule_mask.reshape(B, 1, 1), h_final

    def _eval_energy_forces_with_hidden(
        self,
        x: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Optional[Tensor] = None,
        molecule_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        x_prep, z_prep, a_mask, m_mask, edge_mask = self._prepare_inputs(
            x.detach(), atomic_numbers, atom_mask, molecule_mask
        )
        _, h_list, _, cutoff_mask, _, deg_i = self._forward_trunk(
            x_prep, z_prep, a_mask, edge_mask, collect_intermediates=True
        )
        u_total, forces, h_final = self._decoupled_force_backward(
            x_prep, h_list, a_mask, m_mask, edge_mask, cutoff_mask, deg_i
        )
        return u_total, forces, h_final, x_prep, z_prep, a_mask, m_mask

    def compute_energy(
        self,
        x: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Optional[Tensor] = None,
        molecule_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Computes total potential energy U(x) -> shape (B,)."""
        x, atomic_numbers, atom_mask, molecule_mask, edge_mask = self._prepare_inputs(
            x, atomic_numbers, atom_mask, molecule_mask
        )
        h, _, _, _, _, _ = self._forward_trunk(x, atomic_numbers, atom_mask, edge_mask, collect_intermediates=False)
        return self._readout_energy(h, atom_mask, molecule_mask)

    def compute_solvation_readouts(
        self,
        x: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Optional[Tensor] = None,
        molecule_mask: Optional[Tensor] = None,
        total_charge: Optional[Tensor | float] = None,
        base_charges: Optional[Tensor] = None,
        solvent_features: Optional[Tensor] = None,
        solvent_hbond_capacity: Optional[Union[float, Tensor]] = None,
        detach_trunk: bool = False,
        return_global: bool = False,
    ) -> Tuple[Tensor, ...]:
        """Predicts conserved quantum charges q_i(x), nonpolar delta_g_vdw, and cooperative delta_g_coop."""
        x, atomic_numbers, atom_mask, molecule_mask, edge_mask = self._prepare_inputs(
            x, atomic_numbers, atom_mask, molecule_mask
        )
        B, N, _ = x.shape
        h, _, _, _, _, _ = self._forward_trunk(x, atomic_numbers, atom_mask, edge_mask, collect_intermediates=False)
        if detach_trunk:
            h = h.detach().realize()

        sf = (
            solvent_features
            if solvent_features is not None
            else self.gb_solver.compute_solvent_descriptors(x, atomic_numbers, atom_mask, base_charges=base_charges)
        )
        q_masked, _ = self._readout_charges(h, sf, atom_mask, molecule_mask, total_charge, base_charges, B, N)
        delta_vdw_atomic = (
            _tanh_squash(_eval_node_mlp_aligned(self.vdw_mlp, h, sf), self.max_delta_vdw) * atom_mask
        ).contiguous()
        delta_vdw_mol_atomic = (delta_vdw_atomic * molecule_mask.reshape(B, 1, 1)).sum(axis=(1, 2))

        num_real_nodes = atom_mask.sum(axis=1).maximum(1.0)
        mean_pool = (h * atom_mask).sum(axis=1) / num_real_nodes
        max_pool = (atom_mask > 0.0).where(h, -1e4).max(axis=1)
        h_diff = (h - mean_pool.reshape(B, 1, self.hidden_dim)) * atom_mask
        std_pool = ((h_diff * h_diff).sum(axis=1) / num_real_nodes + 1e-6).sqrt()
        graph_features = Tensor.cat(mean_pool, max_pool, std_pool, dim=-1)

        delta_g_coop = _tanh_squash(
            graph_features.sequential(self.global_mlp).reshape(B), self.max_delta_global
        ) * molecule_mask.reshape(B)
        if solvent_hbond_capacity is not None:
            if isinstance(solvent_hbond_capacity, (int, float)):
                scale: Union[float, Tensor] = math.tanh(max(0.0, float(solvent_hbond_capacity)) / 1.5)
            else:
                s_t = (solvent_hbond_capacity.maximum(0.0) / 1.5).tanh()
                scale = s_t.reshape(1).expand(B) if s_t.numel() == 1 else s_t.reshape(B)
            delta_g_coop = delta_g_coop * scale

        delta_vdw_mol = delta_vdw_mol_atomic + delta_g_coop
        return (
            (q_masked, delta_vdw_mol, delta_vdw_atomic, delta_g_coop, graph_features)
            if return_global
            else (q_masked, delta_vdw_mol, delta_vdw_atomic)
        )

    def compute_ensembled_solvation_readouts(
        self,
        x_ensemble: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Optional[Tensor] = None,
        molecule_mask: Optional[Tensor] = None,
        total_charge: Optional[Union[float, Tensor]] = None,
        base_charges: Optional[Tensor] = None,
        solvent_features: Optional[Tensor] = None,
        solvent_hbond_capacity: Optional[Union[float, Tensor]] = None,
        dielectric_constant: Optional[Union[float, Tensor]] = None,
        gb_solver=None,
        detach_trunk: bool = False,
        internal_energies: Optional[Tensor] = None,
        temperature_k: Optional[Union[float, Tensor]] = None,
        return_global: bool = False,
        validate_env: bool = True,
    ) -> Tuple[Tensor, ...]:
        """Computes Boltzmann conformational ensemble averages across s configurations per molecule."""
        diel_val, temp_val = _validate_ensemble_env(dielectric_constant, temperature_k, validate_tensors=validate_env)
        if len(x_ensemble.shape) == 3:
            x_ensemble = x_ensemble.reshape(1, x_ensemble.shape[0], x_ensemble.shape[1], 3)
        B, s, N, _ = x_ensemble.shape
        x_flat = x_ensemble.reshape(B * s, N, 3)

        z_1 = atomic_numbers.reshape(1, N) if len(atomic_numbers.shape) == 1 else atomic_numbers
        z_flat = _expand_conformer(z_1, B, s, (N,))
        if atom_mask is None:
            atom_mask = (z_1 > 0).cast(dtypes.float32).reshape(-1, N, 1)
        elif len(atom_mask.shape) == 2:
            atom_mask = atom_mask.reshape(-1, N, 1)
        m_flat = _expand_conformer(atom_mask, B, s, (N, 1))
        mol_flat = (
            m_flat[:, 0, 0].ones_like()
            if molecule_mask is None
            else _expand_conformer(
                molecule_mask.reshape(B) if len(molecule_mask.shape) == 2 else molecule_mask, B, s, ()
            )
        )
        bq_flat = _expand_conformer(base_charges, B, s, (N,)) if base_charges is not None else None
        sf_flat = (
            _expand_conformer(solvent_features, B, s, (N, solvent_features.shape[-1]))
            if solvent_features is not None
            else None
        )

        if total_charge is None:
            tq_flat: Optional[Tensor] = None
        elif isinstance(total_charge, (int, float)):
            tq_flat = m_flat[:, 0, 0].zeros_like().reshape(B * s, 1, 1) + float(total_charge)
        elif total_charge.numel() == 1:
            tq_flat = m_flat[:, 0, 0].zeros_like().reshape(B * s, 1, 1) + total_charge.reshape(1, 1, 1).cast(
                dtypes.float32
            )
        else:
            tq_flat = _expand_conformer(total_charge.cast(dtypes.float32), B, s, (1, 1))

        if solvent_hbond_capacity is None or isinstance(solvent_hbond_capacity, (int, float)):
            cap_flat: Optional[Union[float, Tensor]] = (
                None if solvent_hbond_capacity is None else float(solvent_hbond_capacity)
            )
        elif solvent_hbond_capacity.numel() == 1:
            cap_flat = solvent_hbond_capacity.reshape(())
        else:
            cap_flat = _expand_conformer(solvent_hbond_capacity, B, s, ())

        diel_flat: Union[float, Tensor] = (
            (
                diel_val.reshape(1).expand(B * s)
                if diel_val.numel() == 1
                else _expand_conformer(diel_val.cast(dtypes.float32), B, s, ())
            )
            if isinstance(diel_val, Tensor)
            else diel_val
        )

        gb = gb_solver if gb_solver is not None else self.gb_solver
        total_conf, max_chunk = B * s, 1024
        q_list, vdw_list, gcoop_list, gf_list, gb_list = [], [], [], [], []
        for c_start in range(0, total_conf, max_chunk):
            c_end = min(c_start + max_chunk, total_conf)
            sl, single = slice(c_start, c_end), (c_start == 0 and c_end == total_conf)
            cap_c = (
                cap_flat[sl] if (not single and isinstance(cap_flat, Tensor) and len(cap_flat.shape) > 0) else cap_flat
            )
            q_c, vdw_c, _, gcoop_c, gf_c = self.compute_solvation_readouts(
                x=x_flat if single else x_flat[sl],
                atomic_numbers=z_flat if single else z_flat[sl],
                atom_mask=m_flat if single else m_flat[sl],
                molecule_mask=mol_flat if single else mol_flat[sl],
                total_charge=tq_flat if (single or tq_flat is None) else tq_flat[sl],
                base_charges=bq_flat if (single or bq_flat is None) else bq_flat[sl],
                solvent_features=sf_flat if (single or sf_flat is None) else sf_flat[sl],
                solvent_hbond_capacity=cap_c,
                detach_trunk=detach_trunk,
                return_global=True,
            )
            gb_c = gb.compute_solvation_free_energy(
                x=x_flat if single else x_flat[sl],
                charges=q_c,
                atomic_numbers=z_flat if single else z_flat[sl],
                atom_mask=m_flat if single else m_flat[sl],
                dielectric_constant=diel_flat[sl] if (not single and isinstance(diel_flat, Tensor)) else diel_flat,
            )
            if single:
                q_pred, delta_vdw_mol, delta_g_coop, graph_features, gb_tensor = q_c, vdw_c, gcoop_c, gf_c, gb_c
                break
            if detach_trunk:
                Tensor.realize(q_c, vdw_c, gcoop_c, gf_c, gb_c)
            q_list.append(q_c)
            vdw_list.append(vdw_c)
            gcoop_list.append(gcoop_c)
            gf_list.append(gf_c)
            gb_list.append(gb_c)
        else:
            q_pred, delta_vdw_mol = Tensor.cat(*q_list, dim=0), Tensor.cat(*vdw_list, dim=0)
            delta_g_coop, graph_features, gb_tensor = (
                Tensor.cat(*gcoop_list, dim=0),
                Tensor.cat(*gf_list, dim=0),
                Tensor.cat(*gb_list, dim=0),
            )

        if detach_trunk:
            Tensor.realize(q_pred, delta_vdw_mol, delta_g_coop, graph_features, gb_tensor)

        from dens_city.utils.thermo import K_TO_KCAL

        kb_t: Union[float, Tensor] = (
            (temp_val.cast(dtypes.float32).maximum(10.0) * K_TO_KCAL).reshape(1, 1)
            if isinstance(temp_val, Tensor)
            else K_TO_KCAL * max(10.0, float(temp_val))
        )
        if internal_energies is not None:
            e_int, gb_2d = internal_energies.reshape(B, s), gb_tensor.reshape(B, s)
            gb_diff = (gb_2d - gb_2d[:, :1]).maximum(-15.0).minimum(15.0)
            if isinstance(diel_flat, Tensor):
                e_eff = e_int + gb_diff * (diel_flat.reshape(B, s) > 2.5).cast(dtypes.float32)
            else:
                e_eff = e_int + gb_diff if diel_flat > 2.5 else e_int
            valid_mask = (e_int < 500.0).cast(dtypes.float32)
            e_min = (valid_mask > 0.0).where(e_eff, 1e6).min(axis=1, keepdim=True)
            w_unnorm = (-(e_eff - e_min).maximum(0.0).minimum(50.0) / kb_t).exp() * valid_mask
            w_sum = w_unnorm.sum(axis=1, keepdim=True)
            gs_fallback = (Tensor.arange(s) == 0).cast(dtypes.float32).reshape(1, s).expand(B, s)
            w = (w_sum > 1e-6).where(w_unnorm / w_sum.maximum(1e-8), gs_fallback)
        else:
            w = x_ensemble[:, :, 0, 0].ones_like() * (1.0 / float(s))

        total_solv_mean = ((delta_vdw_mol + gb_tensor).reshape(B, s) * w).sum(axis=1)
        gb_mean = (gb_tensor.reshape(B, s) * w).sum(axis=1)
        q_mean = (q_pred.reshape(B, s, N) * w.reshape(B, s, 1)).sum(axis=1)
        if return_global:
            return (
                q_mean,
                total_solv_mean,
                gb_mean,
                (graph_features.reshape(B, s, -1) * w.reshape(B, s, 1)).sum(axis=1),
                (delta_g_coop.reshape(B, s) * w).sum(axis=1),
            )
        return q_mean, total_solv_mean, gb_mean

    def compute_charges(
        self,
        x: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Optional[Tensor] = None,
        molecule_mask: Optional[Tensor] = None,
        total_charge: Optional[Tensor | float] = None,
        base_charges: Optional[Tensor] = None,
        solvent_features: Optional[Tensor] = None,
        detach_trunk: bool = False,
    ) -> Tensor:
        """Predicts conformation-dependent quantum partial charges."""
        return self.compute_solvation_readouts(
            x=x,
            atomic_numbers=atomic_numbers,
            atom_mask=atom_mask,
            molecule_mask=molecule_mask,
            total_charge=total_charge,
            base_charges=base_charges,
            solvent_features=solvent_features,
            detach_trunk=detach_trunk,
        )[0]

    def compute_forces(
        self,
        x: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Optional[Tensor] = None,
        molecule_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Evaluates exact conservative forces F = -grad_x U(x) -> shape (B, N, 3)."""
        return self.compute_energy_and_forces(
            x=x, atomic_numbers=atomic_numbers, atom_mask=atom_mask, molecule_mask=molecule_mask
        )[1]

    def compute_energy_and_forces(
        self,
        x: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Optional[Tensor] = None,
        molecule_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Evaluates total potential energy U(x) and conservative forces F = -grad_x U(x)."""
        u_total, forces, _, _, _, _, _ = self._eval_energy_forces_with_hidden(
            x, atomic_numbers, atom_mask, molecule_mask
        )
        Tensor.realize(u_total, forces)
        clear_param_grads(self)
        return u_total, forces

    def compute_energy_forces_and_charges(
        self,
        x: Tensor,
        atomic_numbers: Tensor,
        atom_mask: Optional[Tensor] = None,
        molecule_mask: Optional[Tensor] = None,
        total_charge: Optional[Tensor | float] = None,
        base_charges: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluates U(x), conservative forces F = -grad_x U(x), and quantum partial charges q(x)."""
        u_total, forces, h_final, x_prep, z_prep, a_mask, m_mask = self._eval_energy_forces_with_hidden(
            x, atomic_numbers, atom_mask, molecule_mask
        )
        B, N, _ = x_prep.shape
        sf = self.gb_solver.compute_solvent_descriptors(x_prep, z_prep, a_mask, base_charges=base_charges)
        q_masked, _ = self._readout_charges(h_final, sf, a_mask, m_mask, total_charge, base_charges, B, N)
        Tensor.realize(u_total, forces, q_masked)
        clear_param_grads(self)
        return u_total, forces, q_masked

    def get_jit_evaluator(self) -> Callable[[Tensor, Tensor, Tensor, Tensor], Tuple[Tensor, Tensor]]:
        """Returns a shape-safe, non-aliasing TinyJit evaluator writing into dedicated output buffers."""
        if self._jit_evaluator is None:
            if params := nn.state.get_parameters(self):
                Tensor.realize(*params)

            def _dispatch(x_in: Tensor, z_in: Tensor, a_mask: Tensor, m_mask: Tensor) -> Tuple[Tensor, Tensor]:
                x_c, z_c, a_c, m_c = (ensure_jit_input(t) for t in (x_in, z_in, a_mask, m_mask))
                key = tuple((tuple(t.shape), t.dtype) for t in (x_c, z_c, a_c, m_c))
                jit_fn = self._jit_by_shape.get(key)
                if jit_fn is None:
                    if len(self._jit_by_shape) >= 8:
                        self._jit_by_shape.clear()

                    @TinyJit
                    def _jit_step(xt: Tensor, zt: Tensor, am: Tensor, mm: Tensor, u_out: Tensor, f_out: Tensor) -> None:
                        u_raw, f_raw, _, _, _, _, _ = self._eval_energy_forces_with_hidden(xt, zt, am, mm)
                        Tensor.realize(u_out.assign(u_raw), f_out.assign(f_raw))
                        clear_param_grads(self)

                    jit_fn = self._jit_by_shape[key] = _jit_step
                B, N, _ = x_c.shape
                u_out = prepare_out_buf(None, (B,), dtypes.float32)
                f_out = prepare_out_buf(None, (B, N, 3), dtypes.float32)
                jit_fn(x_c, z_c, a_c, m_c, u_out, f_out)
                return u_out, f_out

            self._jit_evaluator = _dispatch
        return self._jit_evaluator

    def _get_relax_runner(self, B: int, N: int) -> Dict[str, Any]:
        sk = (B, N)
        if sk in self._relax_runners:
            return self._relax_runners[sk]
        if len(self._relax_runners) >= 8:
            self._relax_runners.clear()
        if params := nn.state.get_parameters(self):
            Tensor.realize(*params)

        x_buf, v_buf = Tensor.zeros(B, N, 3, dtype=dtypes.float32), Tensor.zeros(B, N, 3, dtype=dtypes.float32)
        z_buf, a_buf, m_buf = (
            Tensor.zeros(B, N, dtype=dtypes.float32),
            Tensor.zeros(B, N, 1, dtype=dtypes.float32),
            Tensor.zeros(B, dtype=dtypes.float32),
        )
        lr_buf, disp_buf, disp_floor_buf, mom_buf, ftol_sq_buf = (
            Tensor.zeros(1, 1, 1, dtype=dtypes.float32) for _ in range(5)
        )
        Tensor.realize(x_buf, v_buf, z_buf, a_buf, m_buf, lr_buf, disp_buf, disp_floor_buf, mom_buf, ftol_sq_buf)

        @TinyJit
        def _init_relax(x_in: Tensor, z_in: Tensor, a_in: Tensor, m_in: Tensor, hp_in: Tensor) -> None:
            Tensor.realize(
                x_buf.assign(x_in),
                v_buf.assign(Tensor.zeros(B, N, 3, dtype=dtypes.float32)),
                z_buf.assign(z_in),
                a_buf.assign(a_in),
                m_buf.assign(m_in),
                lr_buf.assign(hp_in[0:1].reshape(1, 1, 1)),
                disp_buf.assign(hp_in[1:2].reshape(1, 1, 1)),
                disp_floor_buf.assign(hp_in[2:3].reshape(1, 1, 1)),
                mom_buf.assign(hp_in[3:4].reshape(1, 1, 1)),
                ftol_sq_buf.assign(hp_in[4:5].reshape(1, 1, 1)),
            )

        @TinyJit
        def _relax_one_step() -> None:
            _, forces = self.compute_energy_and_forces(x_buf, z_buf, a_buf, m_buf)
            g_masked = -forces * a_buf
            g_norm = (g_masked * g_masked).sum(axis=-1, keepdim=True).maximum(1e-12).sqrt()
            v_next = mom_buf * v_buf + lr_buf * (g_masked * (100.0 / g_norm).minimum(1.0))
            v_norm = (v_next * v_next).sum(axis=-1, keepdim=True).maximum(1e-12).sqrt()
            x_cand = x_buf - v_next * (disp_buf / v_norm).minimum(1.0) * a_buf
            f_max_sq = ((forces * forces).sum(axis=-1, keepdim=True) * a_buf).max(axis=1, keepdim=True)
            keep_mask = (f_max_sq < ftol_sq_buf) | ((f_max_sq - f_max_sq) != 0.0)
            Tensor.realize(
                x_buf.assign(keep_mask.where(x_buf, x_cand).detach()),
                v_buf.assign(keep_mask.where(Tensor.zeros_like(v_buf), v_next).detach()),
                lr_buf.assign(lr_buf * 0.98),
                disp_buf.assign((disp_buf * 0.98).maximum(disp_floor_buf)),
            )

        @TinyJit
        def _eval_final(x_out: Tensor, u_out: Tensor, f_out: Tensor) -> None:
            u_f, f_f, _, _, _, _, _ = self._eval_energy_forces_with_hidden(x_buf, z_buf, a_buf, m_buf)
            Tensor.realize(x_out.assign(x_buf), u_out.assign(u_f), f_out.assign(f_f * a_buf))
            clear_param_grads(self)

        entry = {"init_jit": _init_relax, "step_jit": _relax_one_step, "final_jit": _eval_final}
        self._relax_runners[sk] = entry
        return entry

    def get_jit_relaxation_evaluator(
        self,
        relax_steps: int = 50,
        lr: float = 0.008,
        momentum: float = 0.85,
        force_tol: float = 5.0,
        max_disp: float = 0.15,
    ) -> Callable[[Tensor, Tensor, Tensor, Tensor], Tuple[Tensor, Tensor, Tensor]]:
        """Returns a TinyJit Heavy-Ball relaxation evaluator backed by a single persistent runner per (B, N)."""
        n_steps, lr_v, mom_v, tol_v, disp_v = (
            int(relax_steps),
            float(lr),
            float(momentum),
            float(force_tol),
            float(max_disp),
        )
        if n_steps < 0:
            raise ValueError(f"relax_steps must be >= 0, got {relax_steps}")
        for name, val in (("lr", lr_v), ("force_tol", tol_v), ("max_disp", disp_v)):
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {val}")
        if not (math.isfinite(mom_v) and 0.0 <= mom_v <= 1.0):
            raise ValueError(f"momentum must be finite in [0, 1], got {momentum}")

        hp_tensor = Tensor([lr_v, disp_v, min(0.05, disp_v), mom_v, tol_v * tol_v], dtype=dtypes.float32).realize()

        def _run_relax(x_in: Tensor, z_in: Tensor, a_mask: Tensor, m_mask: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
            B, N, _ = x_in.shape
            st = self._get_relax_runner(B, N)
            st["init_jit"](
                ensure_jit_input(x_in.detach().cast(dtypes.float32)),
                ensure_jit_input(z_in.reshape(B, N).cast(dtypes.float32)),
                ensure_jit_input(a_mask.reshape(B, N, 1).cast(dtypes.float32)),
                ensure_jit_input(m_mask.reshape(B).cast(dtypes.float32)),
                hp_tensor,
            )
            step_jit = st["step_jit"]
            for _ in range(n_steps):
                step_jit()
            x_out = prepare_out_buf(None, (B, N, 3), dtypes.float32)
            u_out = prepare_out_buf(None, (B,), dtypes.float32)
            f_out = prepare_out_buf(None, (B, N, 3), dtypes.float32)
            st["final_jit"](x_out, u_out, f_out)
            clear_param_grads(self)
            return x_out, u_out, f_out

        return _run_relax
