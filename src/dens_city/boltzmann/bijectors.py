"""
Differentiable Molecular Coordinate Bijectors and Normalizing Flows in pure tinygrad:
ZMatrixBijector (NeRF internal <-> Cartesian), AffineCouplingLayer, RealNVPFlow,
Base2CartesianFlow (4-channel dyadic Cartesian), and CompositeFlow.
"""

from __future__ import annotations

import functools
import math
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Protocol, Tuple, Union, runtime_checkable
from weakref import WeakKeyDictionary

import numpy as np
from tinygrad import Tensor, dtypes, nn

_LOG_2PI = math.log(2.0 * math.pi)


class FlowForward(NamedTuple):
    """Unified forward-evaluation result returned by any NormalizingFlow."""

    x: Tensor
    log_pz: Tensor
    log_det: Tensor
    u_aux: Optional[Tensor] = None
    j_tor: Optional[Tensor] = None


@runtime_checkable
class NormalizingFlow(Protocol):
    """Uniform protocol shared across all invertible molecular normalizing flows."""

    dim: int

    def sample_latent(
        self,
        n_samples: int,
        *,
        prior: Optional[Any] = None,
        origin: Optional[Tensor] = None,
        pool: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]: ...

    def forward(self, z: Tensor, origin: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]: ...

    def inverse(self, x: Tensor) -> Tuple[Tensor, Tensor]: ...

    def forward_eval(
        self,
        z: Tensor,
        *,
        prior: Optional[Any] = None,
        origin: Optional[Tensor] = None,
        dihedral_quadruplets: Optional[Tensor] = None,
        compute_torsion: bool = False,
    ) -> FlowForward: ...

    def log_prob(self, x: Tensor, *, prior: Optional[Any] = None) -> Tensor: ...


def _std_normal_log_prob(z_flat: Tensor) -> Tensor:
    if z_flat.shape[-1] == 0:
        return Tensor.zeros(z_flat.shape[0], dtype=dtypes.float32)
    return -0.5 * (z_flat * z_flat + _LOG_2PI).sum(axis=-1)


def _finish_origin_log_prob(
    z: Tensor,
    log_det_inv: Tensor,
    dim: int,
    origin_x: Optional[Tensor] = None,
    prior: Optional[Any] = None,
) -> Tensor:
    is_batched = len(log_det_inv.shape) > 0
    if dim == 0:
        log_pz = (
            Tensor.zeros(z.shape[0], dtype=dtypes.float32)
            if is_batched
            else Tensor([0.0], dtype=dtypes.float32).squeeze(0)
        )
    else:
        z_flat = z.reshape(z.shape[0], dim) if is_batched else z.reshape(1, dim)
        log_pz = _std_normal_log_prob(z_flat)
        if not is_batched:
            log_pz = log_pz.squeeze(0)
    if prior is not None and origin_x is not None:
        lp1 = prior.log_prob_1p(origin_x)
        log_pz = log_pz + (lp1 if is_batched else lp1.squeeze(0))
    return log_pz + log_det_inv


def _sample_from_pool(pool: Tensor, n_samples: int, width: int) -> Tensor:
    if pool.shape[0] > 1:
        idx = Tensor.randint(n_samples, high=pool.shape[0])
        return pool[idx].reshape(n_samples, width)
    return pool.reshape(1, width).expand(n_samples, width)


class BaseFlow:
    """Default flat/Cartesian NormalizingFlow adapter implementing sample_latent, forward_eval, and log_prob."""

    dim: int

    def forward(self, z: Tensor, origin: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        raise NotImplementedError

    def inverse(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        raise NotImplementedError

    def sample_latent(
        self,
        n_samples: int,
        *,
        prior: Optional[Any] = None,
        origin: Optional[Tensor] = None,
        pool: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        del origin
        if pool is not None:
            return _sample_from_pool(pool, n_samples, self.dim), None
        if prior is not None:
            return prior.sample(n_samples=n_samples).reshape(n_samples, self.dim), None
        return Tensor.randn(n_samples, self.dim), None

    def forward_eval(
        self,
        z: Tensor,
        *,
        prior: Optional[Any] = None,
        origin: Optional[Tensor] = None,
        dihedral_quadruplets: Optional[Tensor] = None,
        compute_torsion: bool = False,
    ) -> FlowForward:
        del origin
        B = z.shape[0]
        z_flat = z.reshape(B, self.dim)
        x_flat, log_det = self.forward(z_flat)
        if self.dim > 0 and self.dim % 3 == 0:
            x = x_flat.reshape(B, self.dim // 3, 3)
            z_prior = z.reshape(B, self.dim // 3, 3)
        else:
            x = x_flat
            z_prior = z
        log_pz = prior.log_prob(z_prior) if prior is not None else _std_normal_log_prob(z_flat)
        j_tor = (
            compute_cartesian_torsion_loss(x, dihedral_quadruplets)
            if (
                compute_torsion
                and dihedral_quadruplets is not None
                and dihedral_quadruplets.shape[0] > 0
                and len(x.shape) == 3
            )
            else None
        )
        return FlowForward(x=x, log_pz=log_pz, log_det=log_det, u_aux=None, j_tor=j_tor)

    def log_prob(self, x: Tensor, *, prior: Optional[Any] = None) -> Tensor:
        ndim = len(x.shape)
        is_batched = ndim == 3 or (ndim == 2 and x.shape[-1] == self.dim and not (self.dim == 3 and x.shape[0] == 1))
        x_b = x if is_batched else x.unsqueeze(0)
        B = x_b.shape[0]
        z_flat, log_det_inv = self.inverse(x_b.reshape(B, self.dim))
        if prior is not None:
            z_prior = z_flat.reshape(B, self.dim // 3, 3) if (self.dim > 0 and self.dim % 3 == 0) else z_flat
            log_pz = prior.log_prob(z_prior)
        else:
            log_pz = _std_normal_log_prob(z_flat)
        log_qx = log_pz + log_det_inv
        return log_qx if is_batched else log_qx.squeeze(0)


class _OriginConditionedFlow(BaseFlow):
    """Shared latent/origin sampling and prior-origin log-density for origin-conditioned 3D flows."""

    def sample_latent(
        self,
        n_samples: int,
        *,
        prior: Optional[Any] = None,
        origin: Optional[Tensor] = None,
        pool: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        z = Tensor.randn(n_samples, self.dim)
        if origin is not None:
            orig: Optional[Tensor] = origin.reshape(n_samples, 3)
        elif pool is not None:
            orig = _sample_from_pool(pool, n_samples, 3)
        elif prior is not None:
            p_samp = prior.sample(n_samples=n_samples)
            orig = p_samp[:, 0, :].reshape(n_samples, 3) if len(p_samp.shape) == 3 else p_samp.reshape(n_samples, 3)
        else:
            orig = None
        return z, orig

    def _origin_log_pz(self, z_flat: Tensor, prior: Optional[Any], origin: Optional[Tensor]) -> Tensor:
        log_pz = _std_normal_log_prob(z_flat) if self.dim > 0 else Tensor.zeros(z_flat.shape[0], dtype=dtypes.float32)
        if prior is not None and origin is not None:
            log_pz = log_pz + prior.log_prob_1p(origin)
        return log_pz


_ZMATRIX_INDEX_BUFFERS: "WeakKeyDictionary[ZMatrixBijector, Tuple[Tensor, Tensor, Tensor, Tensor]]" = (
    WeakKeyDictionary()
)


def _norm(v: Tensor, eps: float = 1e-8) -> Tensor:
    return (v * v).sum(axis=-1, keepdim=True).maximum(eps).sqrt()


def _unit(v: Tensor, eps: float = 1e-8) -> Tensor:
    return v / _norm(v, eps)


def _batch(t: Tensor, rank: int) -> Tuple[Tensor, bool]:
    return (t, True) if len(t.shape) == rank else (t.unsqueeze(0), False)


def _tensor_atan2(y: Tensor, x: Tensor) -> Tensor:
    safe_x = (x.abs() < 1e-12).where((x < 0).where(-1e-12, 1e-12), x)
    return (y / safe_x).atan() + (x < 0).where((y >= 0).where(math.pi, -math.pi), 0.0)


def _cross(u: Tensor, v: Tensor) -> Tensor:
    return Tensor.stack(
        u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1],
        u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2],
        u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0],
        dim=-1,
    )


def _quadruplet_normals(
    coords_b: Tensor, quadruplets: Union[Tensor, List[Tuple[int, int, int, int]]], eps: float = 1e-8
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    q = quadruplets if isinstance(quadruplets, Tensor) else Tensor(quadruplets, dtype=dtypes.int32)
    q = q.unsqueeze(0) if len(q.shape) == 1 else q
    if q.shape[0] == 0:
        return None
    r1, r2, r3, r4 = coords_b[:, q[:, 0], :], coords_b[:, q[:, 1], :], coords_b[:, q[:, 2], :], coords_b[:, q[:, 3], :]
    v1, v2, v3 = r2 - r1, r3 - r2, r4 - r3
    return _unit(_cross(v1, v2), eps), _unit(_cross(v2, v3), eps), v2


def compute_cartesian_dihedrals(coords: Tensor, quadruplets: Union[Tensor, List[Tuple[int, int, int, int]]]) -> Tensor:
    """Computes dihedral torsion angles phi in (-pi, pi] for 4-atom quadruplets (a, b, c, d)."""
    coords_b, is_batched = _batch(coords, 3)
    norms = _quadruplet_normals(coords_b, quadruplets, eps=1e-8)
    if norms is None:
        res = Tensor.zeros((coords_b.shape[0], 0), dtype=dtypes.float32)
        return res if is_batched else res.squeeze(0)
    n1_hat, n2_hat, v2 = norms
    phi = _tensor_atan2((_cross(n1_hat, _unit(v2, 1e-8)) * n2_hat).sum(axis=-1), (n1_hat * n2_hat).sum(axis=-1))
    return phi if is_batched else phi.squeeze(0)


def compute_cartesian_torsion_loss(
    coords: Tensor, quadruplets: Union[Tensor, List[Tuple[int, int, int, int]]], periodicity: int = 3
) -> Tensor:
    """Evaluates n-fold Fourier rotamer potential J_tor = mean(1 + cos(n * phi)) from 3D coordinates."""
    coords_b, _ = _batch(coords, 3)
    norms = _quadruplet_normals(coords_b, quadruplets, eps=1e-6)
    if norms is None:
        return Tensor([0.0], dtype=dtypes.float32).squeeze(0)
    n1_hat, n2_hat, v2 = norms
    cos_phi = (n1_hat * n2_hat).sum(axis=-1).clip(-1.0 + 1e-6, 1.0 - 1e-6)
    if periodicity == 3:
        return (1.0 + cos_phi * (4.0 * cos_phi * cos_phi - 3.0)).mean()
    sin_phi = (_cross(n1_hat, _unit(v2, 1e-6)) * n2_hat).sum(axis=-1)
    return (1.0 + (_tensor_atan2(sin_phi, cos_phi) * float(periodicity)).cos()).mean()


def compute_torsion_rotamer_loss(phi: Tensor, periodicity: int = 3) -> Tensor:
    return (
        Tensor([0.0], dtype=dtypes.float32).squeeze(0)
        if phi.numel() == 0
        else (1.0 + (phi * float(periodicity)).cos()).mean()
    )


def compute_torsion_boundary_penalty(phi: Tensor) -> Tensor:
    """Noé quadratic torsional invertibility penalty: sum_i max(0, |phi_i| - pi)^2 averaged over batch."""
    if phi.numel() == 0:
        return Tensor([0.0], dtype=dtypes.float32).squeeze(0)
    excess_sq = (phi.abs() - math.pi).maximum(0.0) ** 2
    return excess_sq.sum(axis=-1).mean() if len(phi.shape) >= 2 else excess_sq.mean()


def _nerf_frame(p: Tensor, a: Tensor, d: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    bc_hat = _unit(p - a, 1e-6)
    n_hat = _unit(_cross(a - d, bc_hat), 1e-6)
    return bc_hat, _cross(n_hat, bc_hat), n_hat


def _nerf_step(p: Tensor, a: Tensor, d: Tensor, b_i: Tensor, th_i: Tensor, phi_i: Tensor) -> Tensor:
    bc_hat, n_cross, n_hat = _nerf_frame(p, a, d)
    b_sin = b_i * th_i.sin()
    return p + bc_hat * (-b_i * th_i.cos()) + n_cross * (b_sin * phi_i.cos()) + n_hat * (b_sin * phi_i.sin())


def _nerf_inverse_step(p: Tensor, a: Tensor, d: Tensor, xi: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    bc_hat, n_cross, n_hat = _nerf_frame(p, a, d)
    disp = xi - p
    vx, vy, vz = ((disp * v).sum(axis=-1, keepdim=True) for v in (bc_hat, n_cross, n_hat))
    b_i = _norm(disp, 1e-6)
    return b_i, (-vx / b_i.maximum(1e-4)).clip(-1.0 + 1e-5, 1.0 - 1e-5).acos(), _tensor_atan2(vz, vy)


class ZMatrixBijector:
    """Differentiable bijector mapping internal coordinates <-> 3D Cartesian via NeRF with exact log |det J|."""

    def __init__(self, n_atoms: int, z_indices: Optional[List[Tuple[int, int, int]]] = None):
        if n_atoms < 1:
            raise ValueError(f"n_atoms must be >= 1, got {n_atoms}")
        self.n_atoms = n_atoms
        if z_indices is not None and len(z_indices) != max(0, n_atoms - 3):
            raise ValueError(f"Expected {max(0, n_atoms - 3)} z_indices, got {len(z_indices)}")
        self.z_indices = z_indices if z_indices is not None else [(i - 1, i - 2, i - 3) for i in range(3, n_atoms)]
        if self.z_indices:
            self._index_buffers()

    def _index_buffers(self) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        bufs = _ZMATRIX_INDEX_BUFFERS.get(self)
        if bufs is None:
            p_i, a_i, d_i = ([z[k] for z in self.z_indices] for k in range(3))
            bufs = tuple(
                Tensor(np.asarray(idx, dtype=np.int32), dtype=dtypes.int32)
                for idx in (p_i, a_i, d_i, range(3, self.n_atoms))
            )  # type: ignore[assignment]
            Tensor.realize(*bufs)
            _ZMATRIX_INDEX_BUFFERS[self] = bufs
        return bufs

    def log_jacobian_det(self, bonds: Tensor, angles: Tensor) -> Tensor:
        """Exact canonical-frame Jacobian: ln|b_2| + sum_{i=3}^{N-1} (2 ln|b_i| + ln|sin(th_i)|)."""
        bonds_b, is_batched = _batch(bonds, 2)
        angles_b, _ = _batch(angles, 2)
        log_det = Tensor.zeros(bonds_b.shape[0], dtype=dtypes.float32)
        if self.n_atoms >= 3 and bonds_b.shape[-1] >= 2:
            log_det = log_det + bonds_b[:, 1].abs().maximum(1e-6).log()
        if self.n_atoms >= 4 and bonds_b.shape[-1] >= 3:
            log_det = log_det + 2.0 * bonds_b[:, 2:].abs().maximum(1e-6).log().sum(axis=-1)
        if self.n_atoms >= 4 and angles_b.shape[-1] >= 2:
            log_det = log_det + angles_b[:, 1:].sin().abs().maximum(1e-6).log().sum(axis=-1)
        return log_det if is_batched else log_det.squeeze(0)

    def _unpack_ic(
        self,
        internal_coords: Optional[Union[Tensor, Dict[str, Tensor]]],
        bonds: Optional[Tensor],
        angles: Optional[Tensor],
        torsions: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor, Tensor, bool]:
        n_b, n_a, n_t = max(0, self.n_atoms - 1), max(0, self.n_atoms - 2), max(0, self.n_atoms - 3)
        is_batched = False
        if isinstance(internal_coords, dict):
            bonds, angles, torsions = (
                internal_coords.get("bonds"),
                internal_coords.get("angles"),
                internal_coords.get("torsions"),
            )
            is_batched = bonds is not None and len(bonds.shape) == 2
        elif internal_coords is not None:
            ic_b, is_batched = _batch(internal_coords, 2)
            bonds, angles, torsions = ic_b[:, :n_b], ic_b[:, n_b : n_b + n_a], ic_b[:, n_b + n_a :]
        elif bonds is not None:
            is_batched = len(bonds.shape) == 2
        bonds_b = Tensor.zeros((1, n_b), dtype=dtypes.float32) if bonds is None else _batch(bonds, 2)[0]
        B = bonds_b.shape[0]
        angles_b = Tensor.zeros((B, n_a), dtype=dtypes.float32) if angles is None else _batch(angles, 2)[0]
        torsions_b = Tensor.zeros((B, n_t), dtype=dtypes.float32) if torsions is None else _batch(torsions, 2)[0]
        return bonds_b, angles_b, torsions_b, is_batched

    def forward(
        self,
        internal_coords: Optional[Union[Tensor, Dict[str, Tensor]]] = None,
        bonds: Optional[Tensor] = None,
        angles: Optional[Tensor] = None,
        torsions: Optional[Tensor] = None,
        origin: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        bonds_b, angles_b, torsions_b, is_batched = self._unpack_ic(internal_coords, bonds, angles, torsions)
        B = bonds_b.shape[0]
        log_det = self.log_jacobian_det(bonds_b, angles_b)
        x0 = origin.reshape(B, 3) if origin is not None else Tensor.zeros((B, 3), dtype=dtypes.float32)
        coords: List[Tensor] = [x0]
        if self.n_atoms >= 2:
            coords.append(x0 + bonds_b[:, 0:1].pad(((0, 0), (0, 2))))
        if self.n_atoms >= 3:
            b2, th2 = bonds_b[:, 1:2], angles_b[:, 0:1]
            coords.append(coords[1] + Tensor.cat(-b2 * th2.cos(), b2 * th2.sin(), dim=-1).pad(((0, 0), (0, 1))))
        for idx, (p_i, a_i, d_i) in enumerate(self.z_indices):
            coords.append(
                _nerf_step(
                    coords[p_i],
                    coords[a_i],
                    coords[d_i],
                    bonds_b[:, idx + 2 : idx + 3],
                    angles_b[:, idx + 1 : idx + 2],
                    torsions_b[:, idx : idx + 1],
                )
            )
        all_coords = Tensor.stack(*coords, dim=1)
        return (all_coords, log_det) if is_batched else (all_coords.squeeze(0), log_det.squeeze(0))

    def inverse(self, cartesian_coords: Tensor) -> Tuple[Dict[str, Tensor], Tensor]:
        coords_b, is_batched = _batch(cartesian_coords, 3)
        B = coords_b.shape[0]
        b_parts, a_parts, t_parts = [], [], []
        if self.n_atoms >= 2:
            b_parts.append(_norm(coords_b[:, 1] - coords_b[:, 0], 1e-6))
        if self.n_atoms >= 3:
            v1, v2 = coords_b[:, 0] - coords_b[:, 1], coords_b[:, 2] - coords_b[:, 1]
            b_parts.append(_norm(v2, 1e-6))
            a_parts.append(
                ((v1 * v2).sum(axis=-1, keepdim=True) / (_norm(v1, 1e-6) * _norm(v2, 1e-6)))
                .clip(-1.0 + 1e-5, 1.0 - 1e-5)
                .acos()
            )
        if self.z_indices:
            p_t, a_t, d_t, i_t = self._index_buffers()
            b_rem, th_rem, phi_rem = _nerf_inverse_step(
                coords_b[:, p_t], coords_b[:, a_t], coords_b[:, d_t], coords_b[:, i_t]
            )
            b_parts.append(b_rem.squeeze(-1))
            a_parts.append(th_rem.squeeze(-1))
            t_parts.append(phi_rem.squeeze(-1))
        bonds_out = Tensor.cat(*b_parts, dim=-1) if b_parts else Tensor.zeros((B, 0), dtype=dtypes.float32)
        angles_out = Tensor.cat(*a_parts, dim=-1) if a_parts else Tensor.zeros((B, 0), dtype=dtypes.float32)
        torsions_out = Tensor.cat(*t_parts, dim=-1) if t_parts else Tensor.zeros((B, 0), dtype=dtypes.float32)
        log_det_inv = -self.log_jacobian_det(bonds_out, angles_out)
        raw = {"bonds": bonds_out, "angles": angles_out, "torsions": torsions_out, "origin": coords_b[:, 0]}
        return (raw, log_det_inv) if is_batched else ({k: v.squeeze(0) for k, v in raw.items()}, log_det_inv.squeeze(0))


class AffineCouplingLayer:
    """Invertible RealNVP Affine Coupling Layer with analytical log-det (supports dim == 1 scalar case)."""

    def __init__(self, dim: int, hidden_dim: int = 64, swap: bool = False):
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.dim, self.swap, self.is_scalar = dim, swap, dim == 1
        if self.is_scalar:
            self.dim_a, self.dim_b, self.in_dim, self.out_dim = 1, 0, 1, 1
            self.scalar_s, self.scalar_t = Tensor.zeros(1, dtype=dtypes.float32), Tensor.zeros(1, dtype=dtypes.float32)
            self.net: List[Callable[[Tensor], Tensor]] = []
        else:
            self.dim_a, self.dim_b = dim // 2, dim - dim // 2
            self.in_dim, self.out_dim = (self.dim_b, self.dim_a) if swap else (self.dim_a, self.dim_b)
            h_dim = max(16, hidden_dim)
            self.net = [
                nn.Linear(self.in_dim, h_dim),
                Tensor.relu,
                nn.Linear(h_dim, h_dim),
                Tensor.relu,
                nn.Linear(h_dim, self.out_dim * 2),
            ]

    def _apply_2d(self, x_b: Tensor, reverse: bool) -> Tuple[Tensor, Tensor]:
        if self.is_scalar:
            s = self.scalar_s.tanh()
            y = (x_b - self.scalar_t) * (-s).exp() if reverse else x_b * s.exp() + self.scalar_t
            return y, ((-s) if reverse else s).expand(x_b.shape[0])
        x1, x2 = x_b[..., : self.dim_a], x_b[..., self.dim_a :]
        cond, target = (x2, x1) if self.swap else (x1, x2)
        out = cond.sequential(self.net)
        s, t = out[..., : self.out_dim].tanh(), out[..., self.out_dim :]
        trans = (target - t) * (-s).exp() if reverse else target * s.exp() + t
        y = Tensor.cat(trans, cond, dim=-1) if self.swap else Tensor.cat(cond, trans, dim=-1)
        return y, (-s if reverse else s).sum(axis=-1)

    def _call(self, x: Tensor, reverse: bool) -> Tuple[Tensor, Tensor]:
        x_b, is_batched = _batch(x, 2)
        y, ld = self._apply_2d(x_b, reverse=reverse)
        return (y, ld) if is_batched else (y.squeeze(0), ld.squeeze(0))

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        return self._call(x, reverse=False)

    def inverse(self, y: Tensor) -> Tuple[Tensor, Tensor]:
        return self._call(y, reverse=True)


class RealNVPFlow(BaseFlow):
    """Stacked sequence of RealNVP Affine Coupling Layers with alternating partition masks."""

    def __init__(self, dim: int, n_layers: int = 4, hidden_dim: int = 64):
        self.dim, self.n_layers = dim, n_layers
        self.layers = [AffineCouplingLayer(dim, hidden_dim=hidden_dim, swap=(i % 2 == 1)) for i in range(n_layers)]

    def _run(self, x: Tensor, reverse: bool) -> Tuple[Tensor, Tensor]:
        cur, is_batched = _batch(x, 2)
        log_dets: List[Tensor] = []
        for layer in reversed(self.layers) if reverse else self.layers:
            cur, ld = layer._apply_2d(cur, reverse=reverse)
            log_dets.append(ld)
        total_ld = (
            functools.reduce(Tensor.add, log_dets) if log_dets else Tensor.zeros(cur.shape[0], dtype=dtypes.float32)
        )
        return (cur, total_ld) if is_batched else (cur.squeeze(0), total_ld.squeeze(0))

    def forward(self, x: Tensor, origin: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        del origin
        return self._run(x, reverse=False)

    def inverse(self, y: Tensor) -> Tuple[Tensor, Tensor]:
        return self._run(y, reverse=True)


class Base2CartesianFlow(_OriginConditionedFlow):
    """4-channel Base-2 Augmented Cartesian Normalizing Flow (x, y, z, w) with dim = N_pad * 4 = 2^k."""

    def __init__(self, n_atoms: int, n_layers: int = 4, hidden_dim: int = 64):
        self.n_atoms = 1 << (n_atoms - 1).bit_length() if n_atoms > 1 else 1
        self.channels, self.dim = 4, self.n_atoms * 4
        self.flow = RealNVPFlow(dim=self.dim, n_layers=n_layers, hidden_dim=hidden_dim)

    def forward_with_aux(self, z: Tensor, origin: Optional[Tensor] = None) -> Tuple[Tensor, Tensor, Tensor]:
        is_batched = len(z.shape) == 3 or (len(z.shape) == 2 and z.shape[-1] == self.dim)
        B = z.shape[0] if is_batched else 1
        y_flat, log_det = self.flow.forward(z.reshape(B, self.dim))
        y_4d = y_flat.reshape(B, self.n_atoms, 4)
        coords_3d = y_4d[..., :3] + origin.reshape(B, 1, 3) if origin is not None else y_4d[..., :3]
        aux_w = y_4d[..., 3]
        return (
            (coords_3d, aux_w, log_det) if is_batched else (coords_3d.squeeze(0), aux_w.squeeze(0), log_det.squeeze(0))
        )

    def forward(self, z: Tensor, origin: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        coords_3d, _, log_det = self.forward_with_aux(z, origin=origin)
        return coords_3d, log_det

    def forward_eval(
        self,
        z: Tensor,
        *,
        prior: Optional[Any] = None,
        origin: Optional[Tensor] = None,
        dihedral_quadruplets: Optional[Tensor] = None,
        compute_torsion: bool = False,
    ) -> FlowForward:
        B = z.shape[0]
        z_flat = z.reshape(B, self.dim)
        x, aux_w, log_det = self.forward_with_aux(z_flat, origin=origin)
        u_aux = 0.5 * (aux_w * aux_w).sum(axis=-1)
        log_pz = self._origin_log_pz(z_flat, prior, origin)
        j_tor = (
            compute_cartesian_torsion_loss(x, dihedral_quadruplets)
            if (compute_torsion and dihedral_quadruplets is not None and dihedral_quadruplets.shape[0] > 0)
            else None
        )
        return FlowForward(x=x, log_pz=log_pz, log_det=log_det, u_aux=u_aux, j_tor=j_tor)

    def inverse(
        self, coords: Tensor, aux_w: Optional[Tensor] = None, origin: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        ndim = len(coords.shape)
        is_batched = ndim == 3 or (
            ndim == 2 and (coords.shape[-1] not in (3, 4) or (self.n_atoms == 1 and coords.shape[0] > 1))
        )
        B = coords.shape[0] if is_batched else 1
        ch = (
            coords.shape[-1]
            if (ndim == 3 or (ndim == 2 and coords.shape[-1] in (3, 4)))
            else (4 if coords.shape[-1] == self.n_atoms * 4 else 3)
        )
        c = coords.reshape(B, -1, ch)
        n_in = c.shape[1]
        c_3d = c[..., :3] - origin.reshape(B, 1, 3) if origin is not None else c[..., :3]
        if n_in < self.n_atoms:
            c_3d = c_3d.pad(((0, 0), (0, self.n_atoms - n_in), (0, 0)))
        if aux_w is not None:
            c_4d = Tensor.cat(c_3d, aux_w.reshape(B, self.n_atoms, 1), dim=-1)
        elif ch == 4 and n_in == self.n_atoms:
            c_4d = Tensor.cat(c_3d, c[..., 3:4], dim=-1)
        else:
            c_4d = c_3d.pad(((0, 0), (0, 0), (0, 1)))
        z_flat, log_det_inv = self.flow.inverse(c_4d.reshape(B, self.dim))
        z_out = z_flat.reshape(B, self.n_atoms, 4)
        return (z_out, log_det_inv) if is_batched else (z_out.squeeze(0), log_det_inv.squeeze(0))

    def log_prob(self, x: Tensor, *, prior: Optional[Any] = None) -> Tensor:
        """Evaluates density under the 4-channel Cartesian bijection (atom-0 translation is absorbed in-flow)."""
        _ = prior
        z, log_det_inv = self.inverse(x)
        return _finish_origin_log_prob(z, log_det_inv, self.dim)


class CompositeFlow(_OriginConditionedFlow):
    """Composite Invertible Normalizing Flow chaining RealNVPFlow with ZMatrixBijector."""

    def __init__(
        self,
        n_atoms: int,
        flow: Optional[RealNVPFlow] = None,
        z_indices: Optional[List[Tuple[int, int, int]]] = None,
        n_layers: int = 4,
        hidden_dim: int = 64,
    ):
        if n_atoms < 1:
            raise ValueError(f"n_atoms must be >= 1, got {n_atoms}")
        self.n_atoms = n_atoms
        self.n_bonds, self.n_angles, self.n_torsions = max(0, n_atoms - 1), max(0, n_atoms - 2), max(0, n_atoms - 3)
        self.dim = self.n_bonds + self.n_angles + self.n_torsions
        self.zmat = ZMatrixBijector(n_atoms=n_atoms, z_indices=z_indices)
        self.flow = (
            flow if flow is not None else RealNVPFlow(dim=max(1, self.dim), n_layers=n_layers, hidden_dim=hidden_dim)
        )

    def forward_with_torsions(
        self, z: Tensor, origin: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        z_b, is_batched = _batch(z, 2)
        B = z_b.shape[0]
        if self.dim == 0:
            coords = origin.reshape(B, 1, 3) if origin is not None else Tensor.zeros((B, 1, 3), dtype=dtypes.float32)
            ld = Tensor.zeros(B, dtype=dtypes.float32)
            return (coords, ld, None) if is_batched else (coords.squeeze(0), ld.squeeze(0), None)
        ic_flat, ld_flow = self.flow.forward(z_b)
        bonds = ic_flat[:, : self.n_bonds]
        angles = ic_flat[:, self.n_bonds : self.n_bonds + self.n_angles] if self.n_angles > 0 else None
        torsions = ic_flat[:, self.n_bonds + self.n_angles : self.dim] if self.n_torsions > 0 else None
        coords, ld_zmat = self.zmat.forward(bonds=bonds, angles=angles, torsions=torsions, origin=origin)
        total_ld = ld_flow + ld_zmat
        if is_batched:
            return coords, total_ld, torsions
        return coords.squeeze(0), total_ld.squeeze(0), (torsions.squeeze(0) if torsions is not None else None)

    def forward(self, z: Tensor, origin: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        coords, total_ld, _ = self.forward_with_torsions(z, origin=origin)
        return coords, total_ld

    def forward_eval(
        self,
        z: Tensor,
        *,
        prior: Optional[Any] = None,
        origin: Optional[Tensor] = None,
        dihedral_quadruplets: Optional[Tensor] = None,
        compute_torsion: bool = False,
    ) -> FlowForward:
        del dihedral_quadruplets
        B = z.shape[0]
        z_flat = z.reshape(B, self.dim) if len(z.shape) > 2 else z
        x, log_det, torsions = self.forward_with_torsions(z_flat, origin=origin)
        log_pz = self._origin_log_pz(z_flat, prior, origin)
        j_tor = (
            compute_torsion_rotamer_loss(torsions) + compute_torsion_boundary_penalty(torsions)
            if (compute_torsion and torsions is not None and torsions.shape[-1] > 0)
            else None
        )
        return FlowForward(x=x, log_pz=log_pz, log_det=log_det, u_aux=None, j_tor=j_tor)

    def inverse(self, coords: Tensor) -> Tuple[Tensor, Tensor]:
        coords_b, is_batched = _batch(coords, 3)
        B = coords_b.shape[0]
        if self.dim == 0:
            z_out, ld = Tensor.zeros((B, 0), dtype=dtypes.float32), Tensor.zeros(B, dtype=dtypes.float32)
            return (z_out, ld) if is_batched else (z_out.squeeze(0), ld.squeeze(0))
        ic_dict, ld_zmat = self.zmat.inverse(coords_b)
        parts = (
            [ic_dict["bonds"]]
            + ([ic_dict["angles"]] if self.n_angles > 0 else [])
            + ([ic_dict["torsions"]] if self.n_torsions > 0 else [])
        )
        z, ld_flow = self.flow.inverse(Tensor.cat(*parts, dim=-1))
        total_ld = ld_zmat + ld_flow
        return (z, total_ld) if is_batched else (z.squeeze(0), total_ld.squeeze(0))

    def log_prob(self, x: Tensor, *, prior: Optional[Any] = None) -> Tensor:
        z, log_det_inv = self.inverse(x)
        origin_x = (x if len(log_det_inv.shape) > 0 else x.unsqueeze(0))[:, 0, :] if prior is not None else None
        return _finish_origin_log_prob(z, log_det_inv, self.dim, origin_x=origin_x, prior=prior)
