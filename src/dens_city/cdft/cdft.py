"""
Pure tinygrad Classical Density Functional Theory (cDFT) solver.
Unified BatchedTinyCDFT engine with TinyCDFT as a thin B=1 composition facade
so FMT, WCA, Irving-Kirkwood virial balance, and TinyJit optimization exist once.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Tuple

import numpy as np
from tinygrad import GlobalCounters, Tensor, TinyJit, dtypes, nn
from tinygrad.helpers import Context, getenv, trange

from dens_city.cdft.kernels import KernelBuilder
from dens_city.runtime_helpers import (
    clone_owned,
    ensure_jit_input,
    realize_optimizer_state,
    reset_optimizer_state,
)
from dens_city.utils.thermo import K_PER_A3_TO_BAR, compute_py_excess_mu

if TYPE_CHECKING:
    from dens_city.utils.materials import Material, MolecularBatch

_CDFT_BLOCK_STEPS = 10
_DEFAULT_WALL_SIGMA = 3.4
_DEFAULT_WALL_EPSILON_K = 50.0
_FMT_KEYS = ("w3", "w2", "w1", "w0", "wv2", "wv1")


def _rosenfeld_fmt_phi(n3: Tensor, n2: Tensor, n1: Tensor, n0: Tensor, nv2: Tensor, nv1: Tensor) -> Tensor:
    """Rosenfeld Fundamental Measure Theory excess free energy density Phi_FMT(z) in k_B T / Å^3."""
    one_minus_n3 = 1.0 - n3.minimum(1.0 - 1e-5)
    return (
        -n0 * one_minus_n3.log()
        + (n1 * n2 - nv1 * nv2) / one_minus_n3
        + (n2 * n2 * n2 - 3.0 * n2 * (nv2 * nv2)) / (24.0 * math.pi * (one_minus_n3 * one_minus_n3))
    )


def _irving_kirkwood_virial_k_per_a3(rho: np.ndarray, dv_ext_dz_k: np.ndarray, dz: float) -> float:
    r"""Exact half-box Irving-Kirkwood virial integral: P_wall / k_B = -\int_0^{L_z/2} rho(z) (dV_ext/dz) dz [K/Å^3]."""
    mid = len(rho) // 2
    return -float(np.sum(rho[:mid] * dv_ext_dz_k[:mid]) * dz)


class _CDFTBatch(Protocol):
    batch_size: int
    materials: List[Any]


@dataclass
class _SingleMaterialBatch:
    """Minimal B=1 batch adapter for TinyCDFT with optional per-call thermodynamic/geometry overrides."""

    materials: List[Material]
    slit_width_override: Optional[float] = None
    temperature_override: Optional[float] = None
    bulk_density_override: Optional[float] = None
    batch_size: int = 1


@dataclass
class _BatchArrays:
    slit_widths: List[float]
    dz_vals: List[float]
    temp_vals: List[float]
    rho_bulk_vals: List[float]
    mu_ex_vals: List[float]
    psi_init_list: List[np.ndarray]
    v_ext_list: List[np.ndarray]
    dv_ext_dz_k_list: List[np.ndarray]
    active_flags: List[bool]
    raw_fmt: List[Dict[str, np.ndarray]]
    raw_att_kernels: List[np.ndarray]
    fmt_k_sizes: List[int]
    att_k_sizes: List[int]


class BatchedTinyCDFT:
    """
    Batched Classical Density Functional Theory solver in pure tinygrad.
    Minimizes the Grand Potential functional Omega[psi] simultaneously for B fluids
    in a single TinyJit graph via fused grouped planar convolutions.
    """

    STATIC_FMT_K: int = 41
    STATIC_ATT_K: int = 129

    def __init__(
        self,
        batch: _CDFTBatch,
        n_grid: int = 128,
        learning_rate: float = 0.02,
        wall_sigma: float = _DEFAULT_WALL_SIGMA,
        wall_epsilon_k: float = _DEFAULT_WALL_EPSILON_K,
        *,
        static_kernel_sizes: bool = True,
    ):
        self.batch: _CDFTBatch = batch
        self.batch_size: int = int(batch.batch_size)
        self.n_grid: int = int(n_grid)
        self.materials: List[Any] = list(getattr(batch, "materials", []))
        self.wall_sigma: float = float(wall_sigma)
        self.wall_epsilon_k: float = float(wall_epsilon_k)
        self.learning_rate: float = float(learning_rate)

        arrays = self._extract_batch_arrays(batch)
        self._bind_host_metadata(arrays)

        min_fmt = self.STATIC_FMT_K if static_kernel_sizes else 1
        min_att = self.STATIC_ATT_K if static_kernel_sizes else 1
        self.max_fmt_k = max(min_fmt, max(arrays.fmt_k_sizes, default=min_fmt)) | 1
        self.max_att_k = max(min_att, max(arrays.att_k_sizes, default=min_att)) | 1
        self.fmt_pad = (self.max_fmt_k - 1) // 2
        self.att_pad = (self.max_att_k - 1) // 2

        (
            self.fmt_kernels,
            self.att_kernel,
            self.dz,
            self.temperature_k,
            self.bulk_density,
            self.mu_ex,
            mol_mask,
            self.v_ext,
            self.psi,
        ) = self._build_reset_inputs(batch, arrays, arrays.mu_ex_vals)
        self.molecule_mask = clone_owned(mol_mask)
        self.inv_n_active = 1.0 / self.molecule_mask.sum().maximum(1.0)
        self.psi.requires_grad = True
        Tensor.realize(self.molecule_mask, self.inv_n_active)

        opt_type = nn.optim.Muon if getenv("MUON") else nn.optim.SGD if getenv("SGD") else nn.optim.Adam
        self.opt = opt_type([self.psi], lr=self.learning_rate)
        realize_optimizer_state(self.opt)
        self._reset_jit = TinyJit(self._apply_reset_jit)
        self.train_step = TinyJit(self._train_step)
        self.train_block = TinyJit(self._train_block)

    def _bind_host_metadata(self, arrays: _BatchArrays) -> None:
        self.slit_widths: List[float] = arrays.slit_widths
        self.dz_vals: List[float] = arrays.dz_vals
        self.temp_vals: List[float] = arrays.temp_vals
        self.rho_bulk_vals: List[float] = arrays.rho_bulk_vals
        self.dv_ext_dz_k_list: List[np.ndarray] = arrays.dv_ext_dz_k_list
        self.active_flags: List[bool] = arrays.active_flags

    @staticmethod
    def _center_place(arr: np.ndarray, target_k: int) -> np.ndarray:
        k_len = len(arr)
        if k_len > target_k:
            crop = (k_len - target_k) // 2
            arr = arr[crop : crop + target_k]
            k_len = target_k
        out = np.zeros(target_k, dtype=np.float32)
        start = (target_k - k_len) // 2
        out[start : start + k_len] = arr
        return out

    def _build_reset_inputs(
        self, batch: _CDFTBatch, arrays: _BatchArrays, mu_ex_vals: List[float]
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        b = self.batch_size
        fmt_np = np.zeros((b, 6, self.max_fmt_k, 1), dtype=np.float32)
        att_np = np.zeros((b, 1, self.max_att_k, 1), dtype=np.float32)
        for i in range(b):
            for c, k_name in enumerate(_FMT_KEYS):
                fmt_np[i, c, :, 0] = self._center_place(arrays.raw_fmt[i][k_name], self.max_fmt_k)
            att_np[i, 0, :, 0] = self._center_place(arrays.raw_att_kernels[i], self.max_att_k)

        raw_mask = getattr(batch, "molecule_mask", None)
        mol_mask = (
            raw_mask.cast(dtypes.float32).reshape(1, b, 1, 1)
            if raw_mask is not None
            else Tensor.ones(1, b, 1, 1, dtype=dtypes.float32)
        )
        inputs = (
            Tensor(fmt_np.reshape(6 * b, 1, self.max_fmt_k, 1), dtype=dtypes.float32),
            Tensor(att_np, dtype=dtypes.float32),
            Tensor(np.array(arrays.dz_vals, dtype=np.float32).reshape(1, b, 1, 1)),
            Tensor(np.array(arrays.temp_vals, dtype=np.float32).reshape(1, b, 1, 1)),
            Tensor(np.array(arrays.rho_bulk_vals, dtype=np.float32).reshape(1, b, 1, 1)),
            Tensor(np.array(mu_ex_vals, dtype=np.float32).reshape(1, b, 1, 1)),
            mol_mask,
            Tensor(np.array(arrays.v_ext_list, dtype=np.float32).reshape(1, b, self.n_grid, 1)),
            Tensor(np.array(arrays.psi_init_list, dtype=np.float32).reshape(1, b, self.n_grid, 1)),
        )
        Tensor.realize(*inputs)
        return tuple(ensure_jit_input(t) for t in inputs)  # type: ignore[return-value]

    def _apply_reset_jit(
        self,
        fmt_k: Tensor,
        att_k: Tensor,
        dz: Tensor,
        temp_k: Tensor,
        rho_b: Tensor,
        mu_ex: Tensor,
        mol_mask: Tensor,
        v_ext: Tensor,
        psi_init: Tensor,
    ) -> None:
        targets = (
            self.fmt_kernels,
            self.att_kernel,
            self.dz,
            self.temperature_k,
            self.bulk_density,
            self.mu_ex,
            self.molecule_mask,
            self.inv_n_active,
            self.v_ext,
            self.psi,
        )
        sources = (
            fmt_k,
            att_k,
            dz,
            temp_k,
            rho_b,
            mu_ex,
            mol_mask,
            1.0 / mol_mask.sum().maximum(1.0),
            v_ext,
            psi_init,
        )
        pending = [dst.assign(src) for dst, src in zip(targets, sources, strict=True)]
        pending.extend(reset_optimizer_state(self.opt, realize=False))
        Tensor.realize(*pending)

    def _can_reuse_precomputed(self, p_data: Optional[Dict[str, Any]], has_override: bool) -> bool:
        """Guards precomputed_cdft_data against mismatched n_grid, wall parameters, or overrides."""
        if p_data is None or has_override:
            return False
        v_ext = p_data.get("v_ext_np")
        return (
            v_ext is not None
            and len(v_ext) == self.n_grid
            and math.isclose(self.wall_sigma, _DEFAULT_WALL_SIGMA, rel_tol=1e-6)
            and math.isclose(self.wall_epsilon_k, _DEFAULT_WALL_EPSILON_K, rel_tol=1e-6)
        )

    def _extract_batch_arrays(self, batch: _CDFTBatch) -> _BatchArrays:
        n_grid = self.n_grid
        mol_mask_np = batch.molecule_mask.numpy() if hasattr(batch, "molecule_mask") else None
        cond_all_np = (
            batch.conditioning.numpy() if hasattr(batch, "conditioning") and batch.conditioning is not None else None
        )
        temp_all_np = batch.temperature_k.numpy() if hasattr(batch, "temperature_k") else None
        rho_all_np = batch.bulk_density_a3.numpy() if hasattr(batch, "bulk_density_a3") else None
        slit_all_np = batch.slit_width_a.numpy() if hasattr(batch, "slit_width_a") else None

        slit_override = getattr(batch, "slit_width_override", None)
        temp_override = getattr(batch, "temperature_override", None)
        rho_override = getattr(batch, "bulk_density_override", None)
        has_override = any(v is not None for v in (slit_override, temp_override, rho_override))
        materials = getattr(batch, "materials", [])

        arrays = _BatchArrays([], [], [], [], [], [], [], [], [], [], [], [], [])
        for b in range(self.batch_size):
            mat = materials[b] if b < len(materials) else None
            is_active = (mat is not None) or (mol_mask_np is not None and float(mol_mask_np[b]) > 0.5)
            arrays.active_flags.append(is_active)

            if not is_active:
                slit_w_b, dz_b, temp_b, rho_b, mu_ex_b = 40.0, 40.0 / n_grid, 300.0, 0.0, 0.0
                fmt = KernelBuilder.build_fmt_planar_kernels_np(3.4, dz_b)
                att_arr, _ = KernelBuilder.build_wca_attraction_kernel_np(3.4, 100.0, dz_b)
                v_ext_np = np.zeros(n_grid, dtype=np.float32)
                dv_ext_k_np = np.zeros(n_grid, dtype=np.float32)
                psi_init_b = np.zeros(n_grid, dtype=np.float32)
            else:
                if mat is not None:
                    sigma_b, eps_b = mat.effective_sigma, mat.effective_epsilon_k
                    temp_b = float(temp_override) if temp_override is not None else float(mat.temperature_k)
                    rho_b = float(rho_override) if rho_override is not None else float(mat.bulk_density_a3)
                    slit_w_b = float(slit_override) if slit_override is not None else max(40.0, 12.0 * sigma_b)
                else:
                    cond_np = cond_all_np[b] if cond_all_np is not None else np.array([3.4, 120.0, 300.0, 0.02, -8.0])
                    sigma_b = float(cond_np[0]) if cond_np[0] > 0.0 else 3.4
                    eps_b = float(cond_np[1]) if cond_np[1] > 0.0 else 120.0
                    temp_b = float(temp_all_np[b]) if temp_all_np is not None else 300.0
                    rho_b = float(rho_all_np[b]) if rho_all_np is not None else float(cond_np[3])
                    slit_w_b = float(slit_all_np[b]) if slit_all_np is not None else max(40.0, 12.0 * sigma_b)

                p_data = getattr(mat, "precomputed_cdft_data", None) if mat is not None else None
                if self._can_reuse_precomputed(p_data, has_override):
                    slit_w_b, dz_b = float(p_data["slit_w"]), float(p_data["dz"])
                    fmt = {k: p_data[f"fmt_{k}"] for k in _FMT_KEYS}
                    att_arr, v_ext_np = p_data["att_arr"], p_data["v_ext_np"]
                    dv_ext_k_np = KernelBuilder.build_slit_wall_potential_derivative_np(
                        n_grid=n_grid,
                        dz=dz_b,
                        fluid_sigma=sigma_b,
                        wall_sigma=self.wall_sigma,
                        wall_epsilon_k=self.wall_epsilon_k,
                    )
                else:
                    dz_b = slit_w_b / n_grid
                    fmt = KernelBuilder.build_fmt_planar_kernels_np(sigma_b, dz_b)
                    att_arr, _ = KernelBuilder.build_wca_attraction_kernel_np(sigma_b, eps_b, dz_b)
                    v_ext_k_np, dv_ext_k_np = KernelBuilder.build_slit_wall_np(
                        n_grid=n_grid,
                        dz=dz_b,
                        fluid_sigma=sigma_b,
                        wall_sigma=self.wall_sigma,
                        wall_epsilon_k=self.wall_epsilon_k,
                    )
                    v_ext_np = v_ext_k_np / temp_b

                mu_ex_b = compute_py_excess_mu(rho_b, sigma_b, temp_b, att_integral_k=float(att_arr.sum()) * dz_b)
                eta_b = (math.pi / 6.0) * rho_b * (sigma_b**3)
                psi_init_b = np.clip(-v_ext_np, -50.0, math.log(0.60 / max(1e-4, eta_b)))

            arrays.slit_widths.append(slit_w_b)
            arrays.dz_vals.append(dz_b)
            arrays.temp_vals.append(temp_b)
            arrays.rho_bulk_vals.append(rho_b)
            arrays.mu_ex_vals.append(mu_ex_b)
            arrays.psi_init_list.append(psi_init_b)
            arrays.v_ext_list.append(v_ext_np)
            arrays.dv_ext_dz_k_list.append(dv_ext_k_np)
            arrays.raw_fmt.append(fmt)
            arrays.fmt_k_sizes.append(len(fmt["w3"]))
            arrays.raw_att_kernels.append(att_arr)
            arrays.att_k_sizes.append(len(att_arr))

        return arrays

    def reset_batch(self, batch: _CDFTBatch) -> None:
        """Atomically re-binds batch parameters in-place via .assign() without invalidating TinyJit graphs."""
        if int(batch.batch_size) != self.batch_size:
            raise ValueError(f"reset_batch expects batch_size={self.batch_size}, got {batch.batch_size}")

        # Extract and validate BEFORE mutating any host or device state (atomic on failure)
        arrays = self._extract_batch_arrays(batch)
        for b, k_fmt in enumerate(arrays.fmt_k_sizes):
            if arrays.active_flags[b] and k_fmt > self.max_fmt_k:
                raise ValueError(
                    f"Slot {b} FMT kernel size {k_fmt} exceeds compiled max_fmt_k={self.max_fmt_k}; "
                    "cropping FMT weights would violate Rosenfeld measure integrals."
                )

        # Keep mu_ex thermodynamically consistent if any attractive kernel is cropped to max_att_k
        mu_ex_vals = list(arrays.mu_ex_vals)
        for b, raw_att in enumerate(arrays.raw_att_kernels):
            if arrays.active_flags[b] and len(raw_att) > self.max_att_k:
                crop = (len(raw_att) - self.max_att_k) // 2
                cropped_sum = float(raw_att[crop : crop + self.max_att_k].sum()) * arrays.dz_vals[b]
                raw_sum = float(raw_att.sum()) * arrays.dz_vals[b]
                mu_ex_vals[b] += (arrays.rho_bulk_vals[b] * (cropped_sum - raw_sum)) / max(1e-6, arrays.temp_vals[b])

        inputs = self._build_reset_inputs(batch, arrays, mu_ex_vals)
        self._reset_jit(*inputs)
        if hasattr(self.opt, "t") and not isinstance(self.opt.t, Tensor):
            self.opt.t = 0
        self.psi.grad = None

        self.batch = batch
        self.materials = list(getattr(batch, "materials", []))
        self._bind_host_metadata(arrays)

    def compute_density(self) -> Tensor:
        """Computes strictly positive density field rho = rho_bulk * exp(psi): shape (1, B, N_grid, 1)."""
        return self.psi.exp() * self.bulk_density

    def grand_potential(self) -> Tensor:
        """Evaluates Omega[rho] / (k_B T) for all B fluids via a single fused 6-channel FMT conv2d."""
        rho = self.compute_density()
        g = self.batch_size
        n_all = rho.conv2d(self.fmt_kernels, groups=g, padding=(self.fmt_pad, 0)).reshape(1, g, 6, self.n_grid, 1)
        n_all = n_all * self.dz.reshape(1, g, 1, 1, 1)
        n3, n2, n1, n0, nv2, nv1 = (n_all[:, :, i, :, :] for i in range(6))
        att_conv = rho.conv2d(self.att_kernel, groups=g, padding=(self.att_pad, 0))

        omega_cell = (
            (rho * self.psi - (rho - self.bulk_density))
            + (rho * self.v_ext)
            + _rosenfeld_fmt_phi(n3, n2, n1, n0, nv2, nv1)
            + (0.5 * rho * att_conv * self.dz / self.temperature_k)
            - (rho * self.mu_ex)
        ) * (self.dz * self.molecule_mask)
        return omega_cell.reshape(g, self.n_grid).sum(axis=1).contiguous().sum() * self.inv_n_active

    @Context(TRAINING=1)
    def _train_step(self) -> Tensor:
        Tensor.training = True
        self.opt.zero_grad()
        loss = self.grand_potential().backward()
        return loss.realize(*self.opt.schedule_step())

    @Context(TRAINING=1)
    def _train_block(self) -> Tensor:
        Tensor.training = True
        step_losses = []
        for _ in range(_CDFT_BLOCK_STEPS):
            self.opt.zero_grad()
            loss = self.grand_potential().backward()
            Tensor.realize(loss, *self.opt.schedule_step())
            step_losses.append(loss)
        return Tensor.stack(*step_losses).realize()

    def solve(self, steps: int = 50, verbose: bool = False) -> List[float]:
        losses: List[float] = []
        n_blocks, rem = divmod(steps, _CDFT_BLOCK_STEPS)
        iterator = trange(n_blocks) if (verbose and n_blocks > 0) else range(n_blocks)
        for _ in iterator:
            GlobalCounters.reset()
            losses.extend(float(v) for v in self.train_block().numpy().tolist())
        for _ in range(rem):
            GlobalCounters.reset()
            losses.append(float(self.train_step().item()))
        return losses

    def get_density_profiles(self) -> List[np.ndarray]:
        rho_all = self.compute_density().reshape(self.batch_size, self.n_grid).numpy()
        return [rho_all[b].copy() for b in range(self.batch_size)]

    def get_observables(
        self, rho_profiles: Optional[List[np.ndarray]] = None
    ) -> Tuple[List[np.ndarray], List[float], List[float], List[float]]:
        """Extracts (profiles, wall_pressures_bar, contact_ratios, excess_adsorptions) in a single sync."""
        profiles = rho_profiles if rho_profiles is not None else self.get_density_profiles()
        pressures, ratios, gammas = [], [], []
        for b in range(self.batch_size):
            if not self.active_flags[b]:
                pressures.append(0.0)
                ratios.append(0.0)
                gammas.append(0.0)
                continue
            f_k = _irving_kirkwood_virial_k_per_a3(profiles[b], self.dv_ext_dz_k_list[b], self.dz_vals[b])
            pressures.append(f_k * K_PER_A3_TO_BAR)
            ratios.append(float((f_k / max(1e-6, self.temp_vals[b])) / max(1e-12, self.rho_bulk_vals[b])))
            gammas.append(float(np.sum(profiles[b] - self.rho_bulk_vals[b]) * self.dz_vals[b]))
        return profiles, pressures, ratios, gammas

    def get_wall_contact_pressures(self, rho_profiles: Optional[List[np.ndarray]] = None) -> List[float]:
        return self.get_observables(rho_profiles)[1]

    def get_contact_ratios(self, rho_profiles: Optional[List[np.ndarray]] = None) -> List[float]:
        return self.get_observables(rho_profiles)[2]

    def get_excess_adsorptions(self, rho_profiles: Optional[List[np.ndarray]] = None) -> List[float]:
        return self.get_observables(rho_profiles)[3]


class TinyCDFT:
    """Thin B=1 composition facade over BatchedTinyCDFT for single-material variational cDFT."""

    def __init__(
        self,
        material: Material,
        n_grid: int = 128,
        slit_width_a: Optional[float] = None,
        temperature_k: Optional[float] = None,
        bulk_density_a3: Optional[float] = None,
        learning_rate: float = 0.01,
        wall_sigma: Optional[float] = None,
        wall_epsilon_k: float = _DEFAULT_WALL_EPSILON_K,
    ):
        self.material = material
        self._engine = BatchedTinyCDFT(
            batch=_SingleMaterialBatch(
                materials=[material],
                slit_width_override=slit_width_a,
                temperature_override=temperature_k,
                bulk_density_override=bulk_density_a3,
            ),
            n_grid=n_grid,
            learning_rate=learning_rate,
            wall_sigma=_DEFAULT_WALL_SIGMA if wall_sigma is None else wall_sigma,
            wall_epsilon_k=wall_epsilon_k,
            static_kernel_sizes=False,
        )
        self.n_grid = self._engine.n_grid
        self.slit_width_a = self._engine.slit_widths[0]
        self.dz_val = self._engine.dz_vals[0]
        self.temp_val = self._engine.temp_vals[0]
        self.bulk_rho_val = self._engine.rho_bulk_vals[0]
        self.train_step = self._engine.train_step
        self.train_block = self._engine.train_block

    @property
    def v_ext(self) -> Tensor:
        return self._engine.v_ext

    @v_ext.setter
    def v_ext(self, value: Tensor) -> None:
        self._engine.v_ext = value

    @property
    def psi(self) -> Tensor:
        return self._engine.psi

    @psi.setter
    def psi(self, value: Tensor) -> None:
        self._engine.psi = value

    def compute_density(self) -> Tensor:
        return self._engine.compute_density()

    def grand_potential(self) -> Tensor:
        return self._engine.grand_potential()

    def solve(self, steps: int = 300, verbose: bool = True) -> Dict[str, Any]:
        """Runs variational free energy minimization and returns single-material observables."""
        losses = self._engine.solve(steps=steps, verbose=verbose)
        profiles, pressures, _, gammas = self._engine.get_observables()
        rho_final = profiles[0]
        return {
            "material": self.material.name,
            "loss_history": losses,
            "final_loss": losses[-1] if losses else 0.0,
            "rho": rho_final,
            "z_coords": np.linspace(0.5 * self.dz_val, self.slit_width_a - 0.5 * self.dz_val, self.n_grid),
            "wall_pressure_bar": pressures[0],
            "excess_adsorption": gammas[0],
            "peak_density": float(np.max(rho_final)),
            "bulk_density": self.bulk_rho_val,
        }

    def get_density_profile(self) -> np.ndarray:
        return self._engine.get_density_profiles()[0]

    def get_wall_contact_pressure(self) -> float:
        return self._engine.get_wall_contact_pressures()[0]

    def get_contact_ratio(self) -> float:
        return self._engine.get_contact_ratios()[0]

    def get_excess_adsorption(self) -> float:
        return self._engine.get_excess_adsorptions()[0]


_GLOBAL_BATCHED_CDFT: Optional[BatchedTinyCDFT] = None
_GLOBAL_BATCHED_CDFT_LOCK = threading.Lock()


def get_or_create_batched_cdft(
    batch: MolecularBatch,
    batch_size: int,
    n_grid: int = 128,
    learning_rate: float = 0.02,
) -> BatchedTinyCDFT:
    """
    Module-level cached singleton BatchedTinyCDFT reusing compiled JIT schedules.
    Note: `_GLOBAL_BATCHED_CDFT_LOCK` serializes cache lookup/reset only; callers must
    serialize `solve()`/`get_observables()` on the returned singleton.
    """
    global _GLOBAL_BATCHED_CDFT
    with _GLOBAL_BATCHED_CDFT_LOCK:
        if (
            _GLOBAL_BATCHED_CDFT is not None
            and _GLOBAL_BATCHED_CDFT.batch_size == batch_size
            and _GLOBAL_BATCHED_CDFT.n_grid == n_grid
            and math.isclose(_GLOBAL_BATCHED_CDFT.learning_rate, float(learning_rate), rel_tol=1e-9)
        ):
            try:
                _GLOBAL_BATCHED_CDFT.reset_batch(batch)
                return _GLOBAL_BATCHED_CDFT
            except ValueError:
                pass  # Rebuild if new batch requires a larger max_fmt_k than cached JIT graph

        _GLOBAL_BATCHED_CDFT = BatchedTinyCDFT(batch=batch, n_grid=n_grid, learning_rate=learning_rate)
        _GLOBAL_BATCHED_CDFT.reset_batch(batch)
        _GLOBAL_BATCHED_CDFT.reset_batch(batch)
        return _GLOBAL_BATCHED_CDFT
