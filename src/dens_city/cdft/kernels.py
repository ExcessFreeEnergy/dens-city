"""Analytically cell-integrated 1D planar cDFT kernels and confining slit wall potentials."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np


class KernelBuilder:
    """Builds analytically cell-integrated NumPy kernels to eliminate grid aliasing and ringing."""

    @staticmethod
    def build_fmt_planar_kernels_np(sigma: float, dz: float) -> Dict[str, Any]:
        """Analytically integrates Rosenfeld FMT 1D planar weight functions over [z - dz/2, z + dz/2]."""
        r = sigma / 2.0
        k_half = int(math.ceil(r / dz)) + 1
        k_size = 2 * k_half + 1

        z_centers = np.arange(-k_half, k_half + 1, dtype=np.float64) * dz
        z1 = np.maximum(-r, z_centers - 0.5 * dz)
        z2 = np.minimum(r, z_centers + 0.5 * dz)
        valid = z1 < z2

        w3 = np.zeros(k_size, dtype=np.float32)
        w2 = np.zeros(k_size, dtype=np.float32)
        wv2 = np.zeros(k_size, dtype=np.float32)
        if np.any(valid):
            dz_v = z2[valid] - z1[valid]
            w3[valid] = (math.pi * (r * r * dz_v - (z2[valid] ** 3 - z1[valid] ** 3) / 3.0) / dz).astype(np.float32)
            w2[valid] = (2.0 * math.pi * r * dz_v / dz).astype(np.float32)
            wv2[valid] = (math.pi * (z2[valid] ** 2 - z1[valid] ** 2) / dz).astype(np.float32)

        inv_4pi_r = 1.0 / (4.0 * math.pi * r)
        return {
            "w3": w3,
            "w2": w2,
            "w1": (w2 * inv_4pi_r).astype(np.float32),
            "w0": (w2 * (inv_4pi_r / r)).astype(np.float32),
            "wv2": wv2,
            "wv1": (wv2 * inv_4pi_r).astype(np.float32),
            "pad": k_half,
        }

    @staticmethod
    def build_wca_attraction_kernel_np(
        sigma: float, epsilon_k: float, dz: float, r_cut: Optional[float] = None
    ) -> Tuple[np.ndarray, int]:
        r"""Analytically cell-integrates 1D planar WCA attractive dispersion over [z - dz/2, z + dz/2]."""
        cutoff = r_cut if r_cut is not None else 5.0 * sigma
        r_min = (2.0 ** (1.0 / 6.0)) * sigma
        k_half = int(math.ceil(cutoff / dz)) + 1

        pi_eps = math.pi * epsilon_k
        v_rmin = -pi_eps * (r_min**2)
        w_rmin = -(pi_eps / 3.0) * (r_min**3)
        c1 = 8.0 * pi_eps * (-(sigma**12) / (10.0 * (r_min**10)) + (sigma**6) / (4.0 * (r_min**4))) - v_rmin
        anti_w_rmin = 8.0 * pi_eps * ((sigma**12) / (90.0 * (r_min**9)) - (sigma**6) / (12.0 * (r_min**3)))

        if cutoff <= r_min:
            v_rcut = -pi_eps * (cutoff**2)
        else:
            v_rcut = 8.0 * pi_eps * (-(sigma**12) / (10.0 * (cutoff**10)) + (sigma**6) / (4.0 * (cutoff**4))) - c1

        def eval_w(r: np.ndarray) -> np.ndarray:
            r_safe = np.maximum(r, r_min)
            w_in = -(pi_eps / 3.0) * (r**3)
            anti_w = 8.0 * pi_eps * ((sigma**12) / (90.0 * (r_safe**9)) - (sigma**6) / (12.0 * (r_safe**3)))
            w_out = w_rmin - c1 * (r - r_min) + (anti_w - anti_w_rmin)
            return np.where(r <= r_min, w_in, w_out)

        idx = np.arange(-k_half, k_half + 1, dtype=np.int64)
        z_abs = np.abs(idx).astype(np.float64) * dz
        z1 = np.maximum(0.0, z_abs - 0.5 * dz)
        z2 = np.minimum(cutoff, z_abs + 0.5 * dz)

        kernel = np.where(z1 < cutoff, ((z2 - z1) * v_rcut - (eval_w(z2) - eval_w(z1))) / dz, 0.0)
        z_right = min(cutoff, 0.5 * dz)
        kernel[k_half] = 2.0 * (z_right * v_rcut - float(eval_w(np.array([z_right]))[0])) / dz
        return kernel.astype(np.float32), k_half

    @staticmethod
    def build_slit_wall_np(
        n_grid: int,
        dz: float,
        fluid_sigma: Optional[float] = None,
        wall_sigma: float = 3.4,
        wall_epsilon_k: float = 50.0,
        wall_type: str = "stele93",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (V_ext [K], dV_ext/dz [K/Å]) with consistent steric and clamp masking."""
        l_z = n_grid * dz
        f_sig = fluid_sigma if fluid_sigma is not None else wall_sigma
        sigma_wf = 0.5 * (wall_sigma + f_sig)
        prefactor = (2.0 * math.pi * wall_epsilon_k * (sigma_wf**3)) / 3.0
        steric_radius = 0.5 * sigma_wf
        v_wall_inf = 1e6

        z_l = (np.arange(n_grid, dtype=np.float64) + 0.5) * dz
        z_r = l_z - z_l
        is_steric = (z_l <= steric_radius) | (z_r <= steric_radius)

        if wall_type == "stele93":
            zl_s = np.maximum(z_l, steric_radius)
            zr_s = np.maximum(z_r, steric_radius)
            sl = sigma_wf / zl_s
            sr = sigma_wf / zr_s
            v_raw = prefactor * ((2.0 / 15.0) * (sl**9 + sr**9) - (sl**3 + sr**3))
            clamped = is_steric | (v_raw >= v_wall_inf)
            v_vals = np.where(clamped, v_wall_inf, v_raw)
            dv_l = prefactor * (-(6.0 / 5.0) * (sl**9) / zl_s + 3.0 * (sl**3) / zl_s)
            dv_r = -prefactor * (-(6.0 / 5.0) * (sr**9) / zr_s + 3.0 * (sr**3) / zr_s)
            dv_vals = np.where(clamped, 0.0, dv_l + dv_r)
        else:
            v_vals = np.where((z_l < sigma_wf) | (z_r < sigma_wf), v_wall_inf, 0.0)
            dv_vals = np.zeros(n_grid, dtype=np.float64)

        return v_vals.astype(np.float32), dv_vals.astype(np.float32)

    @staticmethod
    def build_slit_wall_potential_np(
        n_grid: int,
        dz: float,
        fluid_sigma: Optional[float] = None,
        wall_sigma: float = 3.4,
        wall_epsilon_k: float = 50.0,
        wall_type: str = "stele93",
    ) -> np.ndarray:
        """Constructs the external confining slit wall potential V_ext(z) in Kelvin."""
        return KernelBuilder.build_slit_wall_np(n_grid, dz, fluid_sigma, wall_sigma, wall_epsilon_k, wall_type)[0]

    @staticmethod
    def build_slit_wall_potential_derivative_np(
        n_grid: int,
        dz: float,
        fluid_sigma: Optional[float] = None,
        wall_sigma: float = 3.4,
        wall_epsilon_k: float = 50.0,
        wall_type: str = "stele93",
    ) -> np.ndarray:
        """Analytically evaluates dV_ext(z)/dz in K/Å for exact Irving-Kirkwood virial balance."""
        return KernelBuilder.build_slit_wall_np(n_grid, dz, fluid_sigma, wall_sigma, wall_epsilon_k, wall_type)[1]
