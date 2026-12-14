"""
cDFT Spatial Prior (Base Distribution) for Normalizing Flows.
Bridges 1D mean-field cDFT equilibrium density profiles with 3D slit-pore particle sampling.
"""

from __future__ import annotations

import math
from typing import Tuple, Union

import numpy as np
from tinygrad import Tensor, dtypes


class CDFTBaseDistribution:
    """Base distribution uniform in (X, Y) and inverse-CDF sampled from rho_cDFT(z) in Z."""

    def __init__(
        self,
        rho_z: Union[np.ndarray, Tensor],
        l_z: float,
        box_size_xy: Tuple[float, float] = (30.0, 30.0),
        n_particles: int = 1,
    ):
        if n_particles < 1:
            raise ValueError(f"n_particles must be >= 1, got {n_particles}")
        self.n_particles, self.l_z = n_particles, float(l_z)
        self.lx, self.ly = float(box_size_xy[0]), float(box_size_xy[1])
        self.area = self.lx * self.ly

        rho_np = rho_z.numpy().astype(np.float64) if isinstance(rho_z, Tensor) else np.asarray(rho_z, dtype=np.float64)
        if len(rho_np) < 2:
            raise ValueError(f"rho_z profile must contain at least 2 grid points, got {len(rho_np)}")
        self.rho_np = np.maximum(rho_np, 1e-12)
        self.n_grid = len(self.rho_np)
        self.dz = self.l_z / float(self.n_grid)
        prob_mass = self.rho_np * self.dz
        self.total_mass = float(np.sum(prob_mass))
        if self.total_mass <= 1e-12:
            raise ValueError("cDFT density profile has zero or negative integral mass.")

        cdf = np.cumsum(prob_mass) / self.total_mass
        cdf[-1] = 1.0  # Guard against float rounding drifting below 1.0 at upper boundary
        self.cdf = np.concatenate([[0.0], cdf])
        self._log_norm = math.log(self.total_mass) + math.log(self.area)
        self.rho_tensor = Tensor(self.rho_np.astype(np.float32), dtype=dtypes.float32)
        self.cdf_tensor = Tensor(self.cdf.astype(np.float32), dtype=dtypes.float32)
        self._cdf_upper = Tensor(cdf.astype(np.float32), dtype=dtypes.float32)
        Tensor.realize(self.rho_tensor, self.cdf_tensor, self._cdf_upper)

    def sample(self, n_samples: int = 1, as_4channel: bool = False) -> Tensor:
        """Draws (n_samples, N, 3/4) configurations purely on-device (squeezed if n_samples == 1)."""
        u_all = Tensor.rand(n_samples, self.n_particles, 3)
        x, y, u = u_all[..., 0] * self.lx, u_all[..., 1] * self.ly, u_all[..., 2]
        k = (u.unsqueeze(-1) >= self._cdf_upper).sum(axis=-1).clip(0, self.n_grid - 1)
        u0, u1 = self.cdf_tensor[k], self.cdf_tensor[(k + 1).clip(0, self.n_grid)]
        z = (k.cast(dtypes.float32) + ((u - u0) / (u1 - u0).maximum(1e-12)).clip(0.0, 1.0)) * self.dz
        channels = (
            (x, y, z, Tensor.zeros(n_samples, self.n_particles, dtype=dtypes.float32)) if as_4channel else (x, y, z)
        )
        pts = Tensor.stack(*channels, dim=-1)
        return pts if n_samples > 1 else pts.squeeze(0)

    def _log_prob_z(self, z: Tensor) -> Tensor:
        u = ((z - 0.5 * self.dz) / self.dz).clip(0.0, self.n_grid - 1 - 1e-5)
        k0 = u.floor().cast(dtypes.int32)
        alpha = u - k0.cast(dtypes.float32)
        rho_interp = (1.0 - alpha) * self.rho_tensor[k0] + alpha * self.rho_tensor[(k0 + 1).clip(0, self.n_grid - 1)]
        return ((z >= 0.0) & (z <= self.l_z)).where(rho_interp, 1e-12).maximum(1e-12).log() - self._log_norm

    def log_prob_1p(self, pos: Tensor) -> Tensor:
        """Single-particle log p_0(r_i) for (B, 3/4), (B, N, 3/4), or unbatched (3,)."""
        if len(pos.shape) == 1:
            return self._log_prob_z(pos[2])
        return self._log_prob_z(pos[..., 0, 2] if len(pos.shape) == 3 else pos[..., 2])

    def log_prob(self, pos: Tensor) -> Tensor:
        """Evaluates log p_0(r_1..r_N) = sum_i [-ln(L_x L_y) + ln rho(z_i) - ln int rho dz]."""
        ndim = len(pos.shape)
        if ndim == 3:
            pos_b, is_batched = pos, True
        elif ndim == 2:
            if pos.shape[-1] in (3, 4):
                is_batched = self.n_particles == 1
                pos_b = pos.unsqueeze(1) if is_batched else pos.unsqueeze(0)
            else:
                pos_b, is_batched = (
                    pos.reshape(-1, self.n_particles, 4 if pos.shape[-1] == self.n_particles * 4 else 3),
                    True,
                )
        else:
            pos_b, is_batched = pos.reshape(1, self.n_particles, -1), False
        log_p = self._log_prob_z(pos_b[..., 2]).sum(axis=-1)
        return log_p if is_batched else log_p.squeeze(0)
