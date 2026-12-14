"""
Microscopic Hamiltonian and Ground-Truth Energy Environment for Many-Body Configurations.
Evaluates O(N^2) pairwise Lennard-Jones/Coulomb interactions (MIC in X/Y) and Steele 9-3 / steric walls in Z.
"""

from __future__ import annotations

import math
import threading
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from tinygrad import Tensor, TinyJit, dtypes, nn

from dens_city.runtime_helpers import clone_owned, ensure_jit_input, prepare_out_buf

if TYPE_CHECKING:
    from dens_city.utils.materials import Material


def _as_scalar(val: Union[float, Tensor]) -> Tensor:
    return val if isinstance(val, Tensor) else Tensor(float(val), dtype=dtypes.float32)


def _as_list(val: Union[List[float], np.ndarray, Tensor]) -> List[float]:
    return val.tolist() if isinstance(val, (np.ndarray, Tensor)) else list(val)


def _pad_row(values: Union[List[float], np.ndarray], target_n: int) -> Tensor:
    arr = np.zeros((1, target_n), dtype=np.float32)
    arr[0, : min(len(values), target_n)] = values[: min(len(values), target_n)]
    return Tensor(arr, dtype=dtypes.float32)


def _is_molecular_batch(obj: Any) -> bool:
    return obj is not None and hasattr(obj, "atom_mask") and hasattr(obj, "molecule_mask")


def regularize_energy(energy: Tensor, e_high: Union[float, Tensor] = 1e4, e_max: Union[float, Tensor] = 1e20) -> Tensor:
    """Noé log-energy regularization: E for E < e_high; e_high + log(min(E, e_max) - e_high + 1)."""
    eh, em = _as_scalar(e_high), _as_scalar(e_max)
    return (energy >= eh).where(eh + ((energy - eh).maximum(0.0).minimum(em - eh) + 1.0).log(), energy)


def regularize_energy_and_forces(
    energy: Tensor, forces: Tensor, e_high: Union[float, Tensor] = 1e4, e_max: Union[float, Tensor] = 1e20
) -> Tuple[Tensor, Tensor]:
    """Applies Noé log-energy regularization to energy and its exact chain-rule factor to forces."""
    eh, em = _as_scalar(e_high), _as_scalar(e_max)
    u_reg = regularize_energy(energy, e_high=eh, e_max=em)
    d_scale = (energy < eh).where(1.0, (energy < em).where(1.0 / ((energy - eh).maximum(0.0) + 1.0), 0.0))
    extra = len(forces.shape) - len(d_scale.shape)
    return u_reg, forces * (d_scale.reshape(*d_scale.shape, *([1] * extra)) if extra > 0 else d_scale)


def _to_pos_3d(pos: Tensor, n_particles: int) -> Tuple[Tensor, bool]:
    """Normalizes (N,3/4), (B,N*3/4), or (B,N,3/4) into padded (B, n_particles, 3) + is_batched."""
    ndim = len(pos.shape)
    if ndim == 3:
        pos_b, is_batched = pos, True
    elif ndim == 2:
        if pos.shape[-1] in (3, 4):
            is_batched = n_particles == 1 and pos.shape[0] > 1
            pos_b = pos.unsqueeze(1) if is_batched else pos.unsqueeze(0)
        else:
            pos_b, is_batched = pos.reshape(-1, n_particles, 4 if pos.shape[-1] == n_particles * 4 else 3), True
    else:
        pos_b, is_batched = pos.reshape(1, -1, 3), False
    if pos_b.shape[1] < n_particles:
        pos_b = pos_b.pad(((0, 0), (0, n_particles - pos_b.shape[1]), (0, 0)))
    return (pos_b if pos_b.shape[-1] == 3 else pos_b[..., :3]), is_batched


def _steele93_wall_potential(
    z: Tensor,
    lz: Union[float, Tensor],
    sigma_wf: Union[float, Tensor],
    steric_radius: Union[float, Tensor],
    wall_prefactor: Union[float, Tensor],
    v_wall_inf: Union[float, Tensor],
    wall_type: str,
) -> Tensor:
    """Steele 9-3 / hard-core slit wall potential in Z for (B, N) coordinates."""
    z_l, z_r = z, lz - z
    if wall_type != "stele93":
        return ((z_l < sigma_wf) | (z_r < sigma_wf)).where(v_wall_inf, 0.0)
    s_safe = steric_radius.maximum(0.5) if isinstance(steric_radius, Tensor) else max(0.5, steric_radius)
    s_l, s_r = sigma_wf / z_l.maximum(s_safe), sigma_wf / z_r.maximum(s_safe)
    s3_l, s3_r = s_l * s_l * s_l, s_r * s_r * s_r
    v_stele = (wall_prefactor * ((2.0 / 15.0) * (s3_l**3 + s3_r**3) - (s3_l + s3_r))).minimum(v_wall_inf)
    return ((z_l <= steric_radius) | (z_r <= steric_radius)).where(v_wall_inf, v_stele)


class _SlitEnergyBase:
    """Shared (B, N, 3) boundary adapter and non-aliasing @TinyJit evaluator for slit-pore Hamiltonians."""

    n_particles: int
    e_high: Optional[Tensor]
    e_max: Optional[Tensor]
    _buffer_version: int
    _eval_jit_cache: Dict[Tuple[Any, ...], Callable[[Tensor, Tensor], None]]

    def _init_base(self, e_high: Optional[float], e_max: float, bufs: List[Tensor]) -> None:
        self._buffer_version, self._eval_jit_cache = 0, {}
        self.e_high = Tensor(float(e_high), dtype=dtypes.float32) if e_high is not None else None
        self.e_max = Tensor(float(e_max), dtype=dtypes.float32) if e_high is not None else None
        if self.e_high is not None and self.e_max is not None:
            bufs.extend((self.e_high, self.e_max))

    def _pair_energy_3d(self, pos_3d: Tensor) -> Tensor:
        raise NotImplementedError

    def _wall_energy_3d(self, pos_3d: Tensor) -> Tensor:
        raise NotImplementedError

    def _energy_3d(self, pos_3d: Tensor, shift: bool = True, regularize: bool = True) -> Tensor:
        del shift
        u = self._pair_energy_3d(pos_3d) + self._wall_energy_3d(pos_3d)
        return self.regularize_energy(u) if (regularize and self.e_high is not None) else u

    def regularize_energy(
        self,
        energy: Tensor,
        e_high: Optional[Union[float, Tensor]] = None,
        e_max: Optional[Union[float, Tensor]] = None,
    ) -> Tensor:
        eh, em = (e_high if e_high is not None else self.e_high), (e_max if e_max is not None else self.e_max)
        return energy if eh is None else regularize_energy(energy, e_high=eh, e_max=em if em is not None else 1e20)

    def compute_wall_energy(self, pos: Tensor) -> Tensor:
        pos_3d, is_batched = _to_pos_3d(pos, self.n_particles)
        u = self._wall_energy_3d(pos_3d)
        return u if is_batched else u.squeeze(0)

    def eval_energy(
        self, pos: Tensor, shift: bool = True, regularize: bool = True, out: Optional[Tensor] = None
    ) -> Tensor:
        """JIT-compiled energy evaluation writing into a dedicated non-aliased output buffer."""
        pos_3d, is_batched = _to_pos_3d(pos, self.n_particles)
        pos_in = ensure_jit_input(pos_3d)
        B = pos_in.shape[0]
        out_dtype = pos_in.dtype if pos_in.dtype in (dtypes.float32, dtypes.float64) else dtypes.float32
        key = (B, pos_in.dtype, out_dtype, shift, regularize, self._buffer_version)
        jit_fn = self._eval_jit_cache.get(key)
        if jit_fn is None:
            if len(self._eval_jit_cache) >= 8:
                self._eval_jit_cache.clear()

            @TinyJit
            def _jit_eval(p_in: Tensor, out_buf: Tensor) -> None:
                out_buf.assign(self._energy_3d(p_in, shift=shift, regularize=regularize).cast(out_buf.dtype)).realize()

            self._eval_jit_cache[key] = jit_fn = _jit_eval

        out_buf = prepare_out_buf(out, (B,), out_dtype)
        jit_fn(pos_in, out_buf)
        return out_buf if is_batched else out_buf.squeeze(0)

    def __call__(self, pos: Tensor, shift: bool = True, regularize: bool = True) -> Tensor:
        pos_3d, is_batched = _to_pos_3d(pos, self.n_particles)
        u = self._energy_3d(pos_3d, shift=shift, regularize=regularize)
        return u if is_batched else u.squeeze(0)


class MicroscopicEnergy(_SlitEnergyBase):
    """Exact 3D microscopic Hamiltonian U(x) in a slit pore (MIC in X/Y, Steele 9-3 / steric walls in Z)."""

    def __init__(
        self,
        material: Optional[Material] = None,
        sigmas: Optional[Union[List[float], np.ndarray, Tensor]] = None,
        epsilons: Optional[Union[List[float], np.ndarray, Tensor]] = None,
        charges: Optional[Union[List[float], np.ndarray, Tensor]] = None,
        box_size: Tuple[float, float, float] = (30.0, 30.0, 40.0),
        r_cut: Optional[float] = None,
        wall_sigma: float = 3.405,
        wall_epsilon_k: float = 119.8,
        wall_type: str = "stele93",
        dielectric_constant: float = 1.0,
        pad_to_128: bool = True,
        pad_to_power_of_2: bool = False,
        target_n_particles: int = 128,
        e_high: Optional[float] = 1e4,
        e_max: float = 1e20,
    ):
        excl_3d: Optional[Tensor] = None
        if _is_molecular_batch(material):
            self.is_batched_energy, self.batch, self.material = True, material, None
            self.batch_size: Optional[int] = material.batch_size  # type: ignore[union-attr]
            self.n_particles = self.n_real_particles = material.n_particles  # type: ignore[union-attr]
            self.sigmas, self.epsilons, self.charges = (
                clone_owned(material.sigmas),
                clone_owned(material.epsilons),
                clone_owned(material.charges),  # type: ignore[union-attr]
            )
            self.is_real_atom, self.molecule_mask = clone_owned(material.atom_mask), clone_owned(material.molecule_mask)  # type: ignore[union-attr]
            excl_3d = getattr(material, "exclusions", None)
        else:
            self.is_batched_energy, self.batch, self.batch_size, self.material = False, None, None, material
            if material is not None:
                s_l, e_l, q_l = (
                    (
                        [s.sigma for s in material.sites],
                        [s.epsilon_k for s in material.sites],
                        [s.charge for s in material.sites],
                    )
                    if material.sites
                    else ([material.effective_sigma], [material.effective_epsilon_k], [material.total_charge])
                )
                raw_excl = getattr(material, "exclusions", None)
                excl_3d = (
                    (raw_excl.unsqueeze(0) if len(raw_excl.shape) == 2 else raw_excl) if raw_excl is not None else None
                )
            elif sigmas is not None and epsilons is not None:
                s_l, e_l = _as_list(sigmas), _as_list(epsilons)
                q_l = _as_list(charges) if charges is not None else [0.0] * len(s_l)
            else:
                raise ValueError(
                    "Must provide either a Material/MolecularBatch instance or explicit (sigmas, epsilons)."
                )
            self.n_real_particles = len(s_l)
            self.n_particles = (
                (1 << (self.n_real_particles - 1).bit_length() if self.n_real_particles > 1 else 1)
                if pad_to_power_of_2
                else (max(self.n_real_particles, target_n_particles) if pad_to_128 else self.n_real_particles)
            )
            self.sigmas, self.epsilons, self.charges = (
                _pad_row(s_l, self.n_particles),
                _pad_row(e_l, self.n_particles),
                _pad_row(q_l, self.n_particles),
            )
            self.is_real_atom = (Tensor.arange(self.n_particles) < self.n_real_particles).float().reshape(1, -1)
            self.molecule_mask = Tensor([1.0], dtype=dtypes.float32)

        lz_val = (
            float(material.slit_width_a.numpy().max())
            if material is not None and getattr(material, "slit_width_a", None) is not None
            else float(box_size[2])
        )
        lx_f, ly_f = float(box_size[0]), float(box_size[1])
        rcut_val = min(float(r_cut), 0.5 * min(lx_f, ly_f)) if r_cut is not None else 0.5 * min(lx_f, ly_f)
        self.r_coul_soft_sq, self.dielectric_constant = 0.36, max(1e-6, float(dielectric_constant))
        self.wall_sigma, self.wall_epsilon_k, self.wall_type = float(wall_sigma), float(wall_epsilon_k), wall_type
        self._lx_f, self._ly_f, self._rcut_f = lx_f, ly_f, rcut_val
        self._rcoul_cut_f = math.sqrt(rcut_val * rcut_val + self.r_coul_soft_sq)
        self._c_coul_f = 167101.0 / self.dielectric_constant

        self._consts = Tensor(
            np.array(
                [
                    lx_f,
                    ly_f,
                    lz_val,
                    rcut_val,
                    self._rcoul_cut_f,
                    self._c_coul_f,
                    1e6,
                ],
                dtype=np.float32,
            )
        )
        self.lx, self.ly, self.lz, self.box_xy = (
            self._consts[0:1],
            self._consts[1:2],
            self._consts[2:3],
            self._consts[0:2],
        )
        self.r_cut, self.r_coul_cut, self.c_coul, self.v_wall_inf = (
            self._consts[3:4],
            self._consts[4:5],
            self._consts[5:6],
            self._consts[6:7],
        )

        # Unified (B_p, N, N) Lorentz-Berthelot pair & Shifted-Force (SF) cutoff tables
        idx = Tensor.arange(self.n_particles)
        self.s_ij = 0.5 * (self.sigmas.unsqueeze(2) + self.sigmas.unsqueeze(1))
        self.e_ij = (self.epsilons.unsqueeze(2) * self.epsilons.unsqueeze(1)).sqrt()
        self.q_ij = self.charges.unsqueeze(2) * self.charges.unsqueeze(1)
        self._triu_upper = (idx.unsqueeze(1) < idx.unsqueeze(0)).float().unsqueeze(0)
        self.triu_mask = (
            self._triu_upper
            * (self.is_real_atom.unsqueeze(2) * self.is_real_atom.unsqueeze(1))
            * self.molecule_mask.reshape(-1, 1, 1)
        )
        if excl_3d is not None:
            self.triu_mask = self.triu_mask * (1.0 - excl_3d).maximum(0.0)

        sr6_cut = ((self.s_ij / self.r_cut) ** 2) ** 3
        self.u_lj_cut = 4.0 * self.e_ij * (sr6_cut * sr6_cut - sr6_cut)
        self.du_lj_cut = -(24.0 * self.e_ij / self.r_cut) * (2.0 * sr6_cut * sr6_cut - sr6_cut)
        self.u_coul_cut = (self.q_ij * self.c_coul) / self.r_coul_cut
        self.du_coul_cut = -(self.q_ij * self.c_coul) / (self.r_coul_cut * self.r_coul_cut)
        self.eye = Tensor.eye(self.n_particles).unsqueeze(0)
        self.sigma_wf = 0.5 * (self.wall_sigma + self.sigmas)
        self.steric_radius = (0.5 * self.sigma_wf) * self.is_real_atom
        self.wall_prefactor = (((2.0 * math.pi * self.wall_epsilon_k) / 3.0) * (self.sigma_wf**3)) * self.is_real_atom
        self._reset_jit_cache: Dict[Tuple[Any, ...], Callable[..., None]] = {}

        bufs = [
            self._consts,
            self.sigmas,
            self.epsilons,
            self.charges,
            self.is_real_atom,
            self.molecule_mask,
            self._triu_upper,
            self.s_ij,
            self.e_ij,
            self.q_ij,
            self.triu_mask,
            self.u_lj_cut,
            self.du_lj_cut,
            self.u_coul_cut,
            self.du_coul_cut,
            self.eye,
            self.sigma_wf,
            self.steric_radius,
            self.wall_prefactor,
        ]
        self._init_base(e_high, e_max, bufs)
        Tensor.realize(*bufs)
        self.has_charges = True if self.is_batched_energy else bool((self.charges.abs() > 1e-6).any().item())
        self._has_dummy_atoms = self.is_batched_energy or (self.n_real_particles < self.n_particles)

    def _compute_pair_energy_masked(self, pos_3d: Tensor, shift: bool = True) -> Tensor:
        diff = pos_3d.unsqueeze(2) - pos_3d.unsqueeze(1)
        dx = diff[..., 0] - self.lx * (diff[..., 0] / self.lx + 0.5).floor()
        dy = diff[..., 1] - self.ly * (diff[..., 1] / self.ly + 0.5).floor()
        r_sq = dx * dx + dy * dy + diff[..., 2] * diff[..., 2]
        r = (r_sq + self.eye + 1e-4).sqrt()
        # Cap sigma/r at 25.0 (4*eps*25^12 ~ 2.9e19 < e_max=1e20) keeping clash gradients alive down to 0.04*sigma
        sr6 = ((self.s_ij / r).minimum(25.0) ** 2) ** 3
        u_lj = 4.0 * self.e_ij * (sr6 * sr6 - sr6)
        u_pair = (u_lj - self.u_lj_cut - self.du_lj_cut * (r - self.r_cut)) if shift else u_lj
        if self.has_charges:
            r_c = (r_sq + self.eye + self.r_coul_soft_sq).sqrt()
            u_c = (self.q_ij * self.c_coul) / r_c
            u_pair = u_pair + ((u_c - self.u_coul_cut - self.du_coul_cut * (r_c - self.r_coul_cut)) if shift else u_c)
        return u_pair * (self.triu_mask * (r <= self.r_cut).float())

    def _compute_wall_energy_per_atom(self, pos_3d: Tensor) -> Tensor:
        v_wall = _steele93_wall_potential(
            pos_3d[..., 2],
            self.lz,
            self.sigma_wf,
            self.steric_radius,
            self.wall_prefactor,
            self.v_wall_inf,
            self.wall_type,
        )
        mol_mask = self.molecule_mask.unsqueeze(1)
        u_atom = (v_wall * self.is_real_atom) * mol_mask
        if self._has_dummy_atoms:
            u_atom = u_atom + (1e-4 * (pos_3d * pos_3d).sum(axis=-1) * ((1.0 - self.is_real_atom) * mol_mask))
        return u_atom

    def _pair_energy_3d(self, pos_3d: Tensor, shift: bool = True) -> Tensor:
        masked = self._compute_pair_energy_masked(pos_3d, shift=shift)
        return (
            masked.sum(axis=-1).contiguous().sum(axis=-1) if self.n_particles >= 32 else masked.flatten(1).sum(axis=-1)
        )

    def _wall_energy_3d(self, pos_3d: Tensor) -> Tensor:
        return self._compute_wall_energy_per_atom(pos_3d).sum(axis=-1)

    def _energy_3d(self, pos_3d: Tensor, shift: bool = True, regularize: bool = True) -> Tensor:
        masked, wall_atom = (
            self._compute_pair_energy_masked(pos_3d, shift=shift),
            self._compute_wall_energy_per_atom(pos_3d),
        )
        # Materialize (B, N) stage for N >= 32 so Tinygrad maps (B, N) to GLOBAL + inner N to parallel GROUP_REDUCE
        u = (
            (masked.sum(axis=-1).contiguous() + wall_atom).sum(axis=-1)
            if self.n_particles >= 32
            else masked.flatten(1).sum(axis=-1) + wall_atom.sum(axis=-1)
        )
        return self.regularize_energy(u) if (regularize and self.e_high is not None) else u

    def compute_pair_energy(self, pos: Tensor, shift: bool = True) -> Tensor:
        pos_3d, is_batched = _to_pos_3d(pos, self.n_particles)
        u = self._pair_energy_3d(pos_3d, shift=shift)
        return u if is_batched else u.squeeze(0)

    def compute_forces(self, pos: Tensor, regularize: bool = True) -> Tuple[Tensor, Tensor]:
        pos_in = pos.detach()
        pos_in.requires_grad = True
        u = self.__call__(pos_in, shift=True, regularize=regularize)
        [grad] = u.sum().gradient(pos_in)
        return u, -grad

    def reset_batch(self, batch: Any) -> None:
        """Re-binds MolecularBatch tables in-place via JITted .assign() without invalidating JIT schedules."""
        if not (self.is_batched_energy and _is_molecular_batch(batch)):
            raise ValueError(
                "MicroscopicEnergy.reset_batch requires an already-batched energy model and MolecularBatch"
            )
        if (batch.batch_size, batch.n_particles) != (self.batch_size, self.n_particles):
            raise ValueError(
                f"MicroscopicEnergy shape mismatch: expected ({self.batch_size}, {self.n_particles}), "
                f"got ({batch.batch_size}, {batch.n_particles})"
            )
        self.batch = batch
        lz_val = (
            float(batch.slit_width_a.numpy().max())
            if getattr(batch, "slit_width_a", None) is not None
            else float(self.lz.numpy()[0])
        )
        c_in = ensure_jit_input(
            Tensor(
                np.array(
                    [
                        self._lx_f,
                        self._ly_f,
                        lz_val,
                        self._rcut_f,
                        self._rcoul_cut_f,
                        self._c_coul_f,
                        1e6,
                    ],
                    dtype=np.float32,
                )
            )
        )
        sig_in = ensure_jit_input(batch.sigmas)
        eps_in = ensure_jit_input(batch.epsilons)
        chg_in = ensure_jit_input(batch.charges)
        mask_in = ensure_jit_input(batch.atom_mask)
        mol_in = ensure_jit_input(batch.molecule_mask)
        excl_3d = getattr(batch, "exclusions", None)
        excl_in = (ensure_jit_input(excl_3d),) if excl_3d is not None else ()
        has_excl = excl_3d is not None
        key = (
            sig_in.shape,
            sig_in.dtype,
            eps_in.dtype,
            chg_in.dtype,
            mask_in.dtype,
            mol_in.dtype,
            has_excl,
            excl_in[0].dtype if has_excl else None,
            self._buffer_version,
        )
        reset_jit = self._reset_jit_cache.get(key)
        if reset_jit is None:
            if len(self._reset_jit_cache) >= 8:
                self._reset_jit_cache.clear()

            @TinyJit
            def _apply_reset(
                c_arg: Tensor,
                sig_arg: Tensor,
                eps_arg: Tensor,
                chg_arg: Tensor,
                mask_arg: Tensor,
                mol_arg: Tensor,
                *opt_excl: Tensor,
            ) -> None:
                s_ij_n = 0.5 * (sig_arg.unsqueeze(2) + sig_arg.unsqueeze(1))
                e_ij_n = (eps_arg.unsqueeze(2) * eps_arg.unsqueeze(1)).sqrt()
                q_ij_n = chg_arg.unsqueeze(2) * chg_arg.unsqueeze(1)
                triu_n = self._triu_upper * (mask_arg.unsqueeze(2) * mask_arg.unsqueeze(1)) * mol_arg.reshape(-1, 1, 1)
                if has_excl:
                    triu_n = triu_n * (1.0 - opt_excl[0].cast(dtypes.float32)).maximum(0.0)
                r_cut_v, r_coul_v, c_coul_v = c_arg[3:4], c_arg[4:5], c_arg[5:6]
                sr6_cut = ((s_ij_n / r_cut_v) ** 2) ** 3
                u_lj_c = 4.0 * e_ij_n * (sr6_cut * sr6_cut - sr6_cut)
                du_lj_c = -(24.0 * e_ij_n / r_cut_v) * (2.0 * sr6_cut * sr6_cut - sr6_cut)
                u_coul_c = (q_ij_n * c_coul_v) / r_coul_v
                du_coul_c = -(q_ij_n * c_coul_v) / (r_coul_v * r_coul_v)
                swf_n = 0.5 * (self.wall_sigma + sig_arg)
                steric_n = (0.5 * swf_n) * mask_arg
                wall_p_n = (((2.0 * math.pi * self.wall_epsilon_k) / 3.0) * (swf_n**3)) * mask_arg
                Tensor.realize(
                    self._consts.assign(c_arg),
                    self.sigmas.assign(sig_arg),
                    self.epsilons.assign(eps_arg),
                    self.charges.assign(chg_arg),
                    self.is_real_atom.assign(mask_arg),
                    self.molecule_mask.assign(mol_arg),
                    self.s_ij.assign(s_ij_n),
                    self.e_ij.assign(e_ij_n),
                    self.q_ij.assign(q_ij_n),
                    self.triu_mask.assign(triu_n),
                    self.u_lj_cut.assign(u_lj_c),
                    self.du_lj_cut.assign(du_lj_c),
                    self.u_coul_cut.assign(u_coul_c),
                    self.du_coul_cut.assign(du_coul_c),
                    self.sigma_wf.assign(swf_n),
                    self.steric_radius.assign(steric_n),
                    self.wall_prefactor.assign(wall_p_n),
                )

            self._reset_jit_cache[key] = reset_jit = _apply_reset
        reset_jit(c_in, sig_in, eps_in, chg_in, mask_in, mol_in, *excl_in)


def _extract_egnn_atoms(
    material: Any, atomic_numbers: Optional[Union[List[int], np.ndarray, Tensor]] = None
) -> Tuple[bool, Optional[int], int, int, Tensor, Tensor, Tensor, Optional[Tensor]]:
    if _is_molecular_batch(material):
        z_raw = (
            material.atomic_numbers
            if getattr(material, "atomic_numbers", None) is not None
            else material.atom_mask * 6.0
        )
        return (
            True,
            material.batch_size,
            material.n_particles,
            material.n_particles,
            z_raw,
            material.atom_mask,
            material.molecule_mask,
            getattr(material, "base_charges", None),
        )
    bq_t: Optional[Tensor] = None
    if material is not None and getattr(material, "sites", None):
        z_vals = [float(getattr(s, "atomic_number", 6)) for s in material.sites]
        bq_t = _pad_row(material.base_charges or material.compute_topological_base_charges(), 128)
    else:
        z_vals = _as_list(atomic_numbers) if atomic_numbers is not None else [6.0] * 128
    n_real = len(z_vals)
    return (
        False,
        None,
        128,
        n_real,
        _pad_row(z_vals, 128),
        _pad_row([1.0] * n_real, 128),
        Tensor([1.0], dtype=dtypes.float32),
        bq_t,
    )


class EGNNMicroscopicEnergy(_SlitEnergyBase):
    """Machine Learned Force Field energy coupling a 7-layer EGNN with 1D Steele 9-3 slit walls."""

    def __init__(
        self,
        material: Optional[Union[Material, Any]] = None,
        egnn_ff: Optional[Any] = None,
        atomic_numbers: Optional[Union[List[int], np.ndarray, Tensor]] = None,
        box_size: Tuple[float, float, float] = (30.0, 30.0, 40.0),
        wall_sigma: float = 3.405,
        wall_epsilon_k: float = 119.8,
        wall_type: str = "stele93",
        wall_fluid_density: Optional[float] = None,
        e_high: Optional[float] = 1e4,
        e_max: float = 1e20,
    ):
        from dens_city.boltzmann.egnn import EGNNForceField

        self.box_size = Tensor(list(box_size), dtype=dtypes.float32)
        self.wall_type, self.wall_sigma, self.eps_wf_k = wall_type, float(wall_sigma), float(wall_epsilon_k)
        self.wall_fluid_density = (
            float(wall_fluid_density)
            if (wall_fluid_density is not None and wall_fluid_density > 0)
            else 1.0 / (self.wall_sigma**3)
        )
        self.egnn_ff = egnn_ff if egnn_ff is not None else EGNNForceField()
        self.v_wall_inf, self._reset_jit_cache = 1e6, {}

        is_b, bs, n_p, n_r, z_t, mask_t, mol_t, bq_t = _extract_egnn_atoms(material, atomic_numbers)
        self.is_batched_energy, self.batch_size, self.n_particles, self.n_real_particles = is_b, bs, n_p, n_r
        self.batch, self.material = (material if is_b else None), (None if is_b else material)
        self.atomic_numbers, self.is_real_atom, self.molecule_mask = (
            clone_owned(z_t),
            clone_owned(mask_t),
            clone_owned(mol_t),
        )
        self.base_charges: Optional[Tensor] = clone_owned(bq_t) if bq_t is not None else None
        self._wall_params_buf = Tensor(self._compute_wall_params_np(material), dtype=dtypes.float32)

        bufs = [self.box_size, self.atomic_numbers, self.is_real_atom, self.molecule_mask, self._wall_params_buf]
        if self.base_charges is not None:
            bufs.append(self.base_charges)
        self._init_base(e_high, e_max, bufs)
        Tensor.realize(*bufs)

    def _compute_wall_params_np(self, material: Any) -> np.ndarray:
        fluid_sigma = self.wall_sigma
        if material is not None:
            if getattr(material, "effective_sigma", None) is not None:
                fluid_sigma = float(material.effective_sigma)
            elif getattr(material, "materials", None):
                sigs = [
                    float(m.effective_sigma)
                    for m in material.materials
                    if getattr(m, "effective_sigma", None) is not None
                ]
                fluid_sigma = sum(sigs) / len(sigs) if sigs else fluid_sigma
        self.sigma_wf = 0.5 * (self.wall_sigma + fluid_sigma)
        self.wall_prefactor = (2.0 * math.pi / 3.0) * (self.sigma_wf**3) * self.wall_fluid_density * self.eps_wf_k
        self.steric_radius = 0.5 * self.sigma_wf
        return np.array([self.sigma_wf, self.wall_prefactor, self.steric_radius], dtype=np.float32)

    def _batch_tensors(self, B: int, N: int) -> Tuple[Tensor, Tensor, Tensor]:
        if self.atomic_numbers.shape[0] == B:
            return self.atomic_numbers, self.is_real_atom, self.molecule_mask
        return self.atomic_numbers.expand(B, N), self.is_real_atom.expand(B, N), self.molecule_mask.expand(B)

    def _pair_energy_3d(self, pos_3d: Tensor) -> Tensor:
        z_in, a_mask, m_mask = self._batch_tensors(pos_3d.shape[0], pos_3d.shape[1])
        # .contiguous() isolates EGNN readout from Steele 9-3 wall fusion to avoid CUDA register-limit launch failure.
        return self.egnn_ff.compute_energy(
            x=pos_3d, atomic_numbers=z_in, atom_mask=a_mask, molecule_mask=m_mask
        ).contiguous()

    def _wall_energy_3d(self, pos_3d: Tensor) -> Tensor:
        _, a_mask, m_mask = self._batch_tensors(pos_3d.shape[0], pos_3d.shape[1])
        v_wall = _steele93_wall_potential(
            pos_3d[..., 2],
            self.box_size[2],
            self._wall_params_buf[0:1],
            self._wall_params_buf[2:3],
            self._wall_params_buf[1:2],
            self.v_wall_inf,
            self.wall_type,
        )
        return (v_wall * a_mask).sum(axis=-1) * m_mask

    def compute_pair_energy(self, pos: Tensor) -> Tensor:
        pos_3d, is_batched = _to_pos_3d(pos, self.n_particles)
        u = self._pair_energy_3d(pos_3d)
        return u if is_batched else u.squeeze(0)

    def compute_forces(self, pos: Tensor, regularize: bool = True) -> Tuple[Tensor, Tensor]:
        """Evaluates U(x) and F = -grad_x U(x) via decoupled layer-by-layer reverse autodiff."""
        orig_shape = pos.shape
        pos_3d, is_batched = _to_pos_3d(pos, self.n_particles)
        pos_3d = pos_3d.realize()
        z_in, a_mask, m_mask = self._batch_tensors(pos_3d.shape[0], pos_3d.shape[1])
        u_egnn, f_egnn = self.egnn_ff.compute_energy_and_forces(
            x=pos_3d, atomic_numbers=z_in, atom_mask=a_mask, molecule_mask=m_mask
        )
        pos_w = pos_3d.detach()
        pos_w.requires_grad = True
        u_wall = self._wall_energy_3d(pos_w)
        [grad_wall] = u_wall.sum().gradient(pos_w)

        u_total, f_total = u_egnn + u_wall, f_egnn - grad_wall
        if regularize and self.e_high is not None:
            u_total, f_total = regularize_energy_and_forces(
                u_total, f_total, e_high=self.e_high, e_max=self.e_max if self.e_max is not None else 1e20
            )
        for p in nn.state.get_parameters(self.egnn_ff):
            p.grad = None

        if len(orig_shape) == 2 and orig_shape[-1] == pos_3d.shape[1] * 3:
            f_out = f_total.reshape(orig_shape)
        elif len(orig_shape) in (2, 3) and orig_shape[-1] in (3, 4) and orig_shape[-2] < pos_3d.shape[1]:
            f_out = f_total[:, : orig_shape[-2], :] if is_batched else f_total[:, : orig_shape[-2], :].squeeze(0)
        else:
            f_out = f_total if is_batched else f_total.squeeze(0)
        return (u_total if is_batched else u_total.squeeze(0)), f_out

    def compute_quantum_charges(
        self, pos: Tensor, total_charge: Optional[Union[Tensor, float]] = None, base_charges: Optional[Tensor] = None
    ) -> Tensor:
        pos_3d, is_batched = _to_pos_3d(pos, self.n_particles)
        B, N, _ = pos_3d.shape
        z_in, a_mask, m_mask = self._batch_tensors(B, N)
        bq_in = base_charges
        if bq_in is None and self.base_charges is not None:
            bq_in = self.base_charges if self.base_charges.shape[0] == B else self.base_charges.expand(B, N)
        q = self.egnn_ff.compute_charges(
            x=pos_3d,
            atomic_numbers=z_in,
            atom_mask=a_mask,
            molecule_mask=m_mask,
            total_charge=total_charge,
            base_charges=bq_in,
        )
        return q if is_batched else q.squeeze(0)

    def reset_batch(self, batch: Any) -> None:
        """Re-binds batch/material parameters in-place via JITted .assign() without invalidating JIT schedules."""
        is_b, bs, n_p, n_r, z_t, mask_t, mol_t, bq_t = _extract_egnn_atoms(batch)
        self.is_batched_energy, self.batch_size, self.n_particles, self.n_real_particles = is_b, bs, n_p, n_r
        self.batch, self.material = (batch if is_b else None), (None if is_b else batch)
        wall_t = Tensor(self._compute_wall_params_np(batch), dtype=dtypes.float32)

        same_shapes = (
            z_t.shape == self.atomic_numbers.shape
            and mask_t.shape == self.is_real_atom.shape
            and mol_t.shape == self.molecule_mask.shape
            and (
                (bq_t is None and self.base_charges is None)
                or (bq_t is not None and self.base_charges is not None and bq_t.shape == self.base_charges.shape)
            )
        )
        if same_shapes:
            w_in = ensure_jit_input(wall_t)
            z_in, m_in, mm_in = ensure_jit_input(z_t), ensure_jit_input(mask_t), ensure_jit_input(mol_t)
            bq_in = (ensure_jit_input(bq_t),) if bq_t is not None else ()
            key = (
                z_in.shape,
                z_in.dtype,
                m_in.dtype,
                mm_in.dtype,
                bq_in[0].dtype if bq_in else None,
                self._buffer_version,
            )
            reset_jit = self._reset_jit_cache.get(key)
            if reset_jit is None:
                if len(self._reset_jit_cache) >= 8:
                    self._reset_jit_cache.clear()
                has_bq = bq_t is not None

                @TinyJit
                def _apply_reset(w_arg: Tensor, z_arg: Tensor, m_arg: Tensor, mm_arg: Tensor, *opt_bq: Tensor) -> None:
                    ops = [
                        self._wall_params_buf.assign(w_arg),
                        self.atomic_numbers.assign(z_arg.cast(dtypes.float32)),
                        self.is_real_atom.assign(m_arg.cast(dtypes.float32)),
                        self.molecule_mask.assign(mm_arg.cast(dtypes.float32)),
                    ]
                    if has_bq and self.base_charges is not None:
                        ops.append(self.base_charges.assign(opt_bq[0].cast(dtypes.float32)))
                    Tensor.realize(*ops)

                self._reset_jit_cache[key] = reset_jit = _apply_reset
            reset_jit(w_in, z_in, m_in, mm_in, *bq_in)
            return

        self.atomic_numbers, self.is_real_atom, self.molecule_mask = (
            clone_owned(z_t),
            clone_owned(mask_t),
            clone_owned(mol_t),
        )
        self.base_charges = clone_owned(bq_t) if bq_t is not None else None
        pending = [self._wall_params_buf.assign(wall_t), self.atomic_numbers, self.is_real_atom, self.molecule_mask]
        if self.base_charges is not None:
            pending.append(self.base_charges)
        Tensor.realize(*pending)
        self._buffer_version += 1
        self._eval_jit_cache.clear()
        self._reset_jit_cache.clear()


_GLOBAL_MICROSCOPIC_ENERGY: Optional[MicroscopicEnergy] = None
_GLOBAL_MICROSCOPIC_ENERGY_LOCK = threading.Lock()


def get_or_create_microscopic_energy(material: Any, pad_to_128: bool = True) -> MicroscopicEnergy:
    """Thread-safe cached singleton MicroscopicEnergy reusing compiled JIT schedules."""
    global _GLOBAL_MICROSCOPIC_ENERGY
    req_batched = _is_molecular_batch(material)
    req_bs = getattr(material, "batch_size", None) if req_batched else None
    req_n = getattr(material, "n_particles", 128) if req_batched else None
    with _GLOBAL_MICROSCOPIC_ENERGY_LOCK:
        if (
            req_batched
            and _GLOBAL_MICROSCOPIC_ENERGY is not None
            and _GLOBAL_MICROSCOPIC_ENERGY.is_batched_energy
            and _GLOBAL_MICROSCOPIC_ENERGY.batch_size == req_bs
            and _GLOBAL_MICROSCOPIC_ENERGY.n_particles == req_n
        ):
            _GLOBAL_MICROSCOPIC_ENERGY.reset_batch(material)
            return _GLOBAL_MICROSCOPIC_ENERGY
        _GLOBAL_MICROSCOPIC_ENERGY = MicroscopicEnergy(material=material, pad_to_128=pad_to_128)
        if req_batched:
            _GLOBAL_MICROSCOPIC_ENERGY.reset_batch(material)
            _GLOBAL_MICROSCOPIC_ENERGY.reset_batch(material)
        return _GLOBAL_MICROSCOPIC_ENERGY


_GLOBAL_EGNN_ENERGY: Optional[EGNNMicroscopicEnergy] = None
_GLOBAL_EGNN_ENERGY_LOCK = threading.Lock()


def get_or_create_egnn_energy(
    material: Any, egnn_ff: Optional[Any] = None, batch_size: int = 64, n_particles: int = 128
) -> EGNNMicroscopicEnergy:
    """Thread-safe cached singleton EGNNMicroscopicEnergy reusing compiled JIT schedules."""
    global _GLOBAL_EGNN_ENERGY
    req_batched = _is_molecular_batch(material)
    req_bs = getattr(material, "batch_size", None) if req_batched else None
    req_n = getattr(material, "n_particles", 128) if req_batched else 128
    del batch_size, n_particles
    with _GLOBAL_EGNN_ENERGY_LOCK:
        if (
            _GLOBAL_EGNN_ENERGY is not None
            and _GLOBAL_EGNN_ENERGY.is_batched_energy == req_batched
            and _GLOBAL_EGNN_ENERGY.batch_size == req_bs
            and _GLOBAL_EGNN_ENERGY.n_particles == req_n
            and (egnn_ff is None or _GLOBAL_EGNN_ENERGY.egnn_ff is egnn_ff)
        ):
            _GLOBAL_EGNN_ENERGY.reset_batch(material)
            return _GLOBAL_EGNN_ENERGY
        _GLOBAL_EGNN_ENERGY = EGNNMicroscopicEnergy(material=material, egnn_ff=egnn_ff)
        if req_batched:
            _GLOBAL_EGNN_ENERGY.reset_batch(material)
            _GLOBAL_EGNN_ENERGY.reset_batch(material)
        return _GLOBAL_EGNN_ENERGY
