"""
Batched Quasi-Newton (L-BFGS) GPU Molecular Geometry Relaxation Solver for dens-city.
Pure on-device vectorized L-BFGS on canonical (B, N, D) persistent buffers with two-loop recursion,
Armijo backtracking, per-molecule NaN/convergence/stall masking, and cached @TinyJit blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from tinygrad import Tensor, TinyJit, dtypes

from dens_city.runtime_helpers import clear_param_grads

_LBFGS_SYNC_BLOCK = 5


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(axis=(-2, -1), keepdim=True)


def _is_finite(t: Tensor) -> Tensor:
    return (t == t) * (t.abs() < 1e30)


def _roll_hist(buf: Tensor, new_slice: Tensor, keep_hist: Tensor, m_hist: int) -> Tensor:
    return Tensor.cat(buf[1:] * keep_hist, new_slice.unsqueeze(0), dim=0) if m_hist > 1 else new_slice.unsqueeze(0)


@dataclass
class LBFGSResult:
    """Results container for batched L-BFGS geometry optimization."""

    x_relaxed: np.ndarray  # (B, N, 3) float32
    final_energies: np.ndarray  # (B,) float32
    initial_energies: np.ndarray  # (B,) float32
    iterations_taken: int
    converged: np.ndarray  # (B,) bool
    rms_forces: np.ndarray  # (B,) float32
    energy_history: List[np.ndarray]  # list of (B,) arrays


@dataclass
class _LBFGSRunner:
    energy_fn: Callable[[Tensor], Tensor]
    x_buf: Tensor
    u_buf: Tensor
    g_buf: Tensor
    mask_buf: Tensor
    n_real_buf: Tensor
    conv_buf: Tensor
    rms_buf: Tensor
    init_fn: Callable[[], Tuple[Tensor, Tensor, Tensor]]
    step_fn: Callable[[], Tuple[Tensor, Tensor]]
    block_fn: Callable[[], Tuple[Tensor, Tensor]]


class BatchedLBFGS:
    """Batched L-BFGS Quasi-Newton Geometry Optimizer on canonical (B, N, D) device buffers."""

    def __init__(
        self,
        m: int = 6,
        max_iter: int = 75,
        grad_tol: float = 1e-3,
        lr: float = 1.0,
        c1: float = 1e-4,
        backtrack_factor: float = 0.5,
        max_line_search_steps: int = 8,
        max_step: float = 0.20,
        verbose: bool = False,
        use_jit: bool = True,
    ):
        self.m, self.max_iter = max(1, int(m)), max(1, int(max_iter))
        self.grad_tol, self.lr, self.c1 = float(grad_tol), float(lr), float(c1)
        self.backtrack_factor, self.max_line_search_steps = float(backtrack_factor), int(max_line_search_steps)
        self.max_step, self.verbose, self.use_jit = max(1e-4, float(max_step)), bool(verbose), bool(use_jit)
        self._runner_cache: Dict[Tuple[int, int, int, int, int, bool], _LBFGSRunner] = {}

    @staticmethod
    def _clear_energy_param_grads(energy_fn: Callable[[Tensor], Tensor]) -> None:
        clear_param_grads(getattr(energy_fn, "egnn_ff", None))

    def _get_or_build_runner(self, energy_fn: Callable[[Tensor], Tensor], B: int, N: int, D: int) -> _LBFGSRunner:
        key = (id(energy_fn), getattr(energy_fn, "_buffer_version", 0), B, N, D, self.use_jit)
        cached = self._runner_cache.get(key)
        if cached is not None and cached.energy_fn is energy_fn:
            return cached

        m_hist, grad_tol, lr_init, c1, bt, max_ls = (
            self.m,
            self.grad_tol,
            self.lr,
            self.c1,
            self.backtrack_factor,
            self.max_line_search_steps,
        )
        eff_max_step = self.max_step / max(1.0, lr_init)
        use_decoupled_forces = hasattr(energy_fn, "egnn_ff") and hasattr(energy_fn, "compute_forces")

        x_buf, g_buf = Tensor.zeros(B, N, D, dtype=dtypes.float32), Tensor.zeros(B, N, D, dtype=dtypes.float32)
        u_buf, conv_buf, rms_buf = (Tensor.zeros(B, dtype=dtypes.float32) for _ in range(3))
        mask_buf = Tensor.ones(B, N, 1, dtype=dtypes.float32)
        n_real_buf = Tensor.full((B, 1, 1), float(N), dtype=dtypes.float32)
        s_hist_buf, y_hist_buf = (Tensor.zeros(m_hist, B, N, D, dtype=dtypes.float32) for _ in range(2))
        rho_hist_buf = Tensor.zeros(m_hist, B, 1, 1, dtype=dtypes.float32)
        Tensor.realize(
            x_buf, u_buf, g_buf, mask_buf, n_real_buf, conv_buf, rms_buf, s_hist_buf, y_hist_buf, rho_hist_buf
        )

        def _eval_u_and_g(x_3d: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
            if use_decoupled_forces:
                u_raw, forces_3d = energy_fn.compute_forces(x_3d.detach())  # type: ignore[attr-defined]
                u, grad_3d = u_raw.reshape(B), -forces_3d.reshape(B, N, D)
            else:
                x_in = x_3d.detach()
                x_in.requires_grad = True
                u = energy_fn(x_in).reshape(B)
                [grad_3d] = u.sum().gradient(x_in)
            g_m = (mask_buf > 0.5).where(grad_3d, 0.0)
            mol_fin = (
                _is_finite(u).cast(dtypes.float32) * _is_finite(g_m).cast(dtypes.float32).flatten(1).min(axis=-1)
            ) > 0.5
            return u, mol_fin.reshape(B, 1, 1).where(g_m, 0.0), mol_fin

        def _init_fn() -> Tuple[Tensor, Tensor, Tensor]:
            u0, g0, fin0 = _eval_u_and_g(x_buf)
            rms0 = (_dot(g0, g0) / n_real_buf).sqrt().reshape(B)
            conv0 = (fin0 * (rms0 < grad_tol)).cast(dtypes.float32)
            Tensor.realize(
                u_buf.assign(u0.detach()),
                g_buf.assign(g0.detach()),
                rms_buf.assign(rms0.detach()),
                conv_buf.assign(conv0.detach()),
                s_hist_buf.assign(Tensor.zeros(m_hist, B, N, D, dtype=dtypes.float32)),
                y_hist_buf.assign(Tensor.zeros(m_hist, B, N, D, dtype=dtypes.float32)),
                rho_hist_buf.assign(Tensor.zeros(m_hist, B, 1, 1, dtype=dtypes.float32)),
            )
            return u_buf, conv_buf, rms_buf

        def _one_lbfgs_step(return_snaps: bool = False) -> Tuple[Tensor, Tensor]:
            active = (1.0 - conv_buf).reshape(B, 1, 1)
            q, alphas = g_buf, []
            for idx in range(m_hist - 1, -1, -1):
                alpha_i = rho_hist_buf[idx] * _dot(s_hist_buf[idx], q)
                alphas.append(alpha_i)
                q = q - alpha_i * y_hist_buf[idx]
            sy_last = _dot(s_hist_buf[m_hist - 1], y_hist_buf[m_hist - 1])
            yy_last = _dot(y_hist_buf[m_hist - 1], y_hist_buf[m_hist - 1])
            gamma = ((sy_last > 1e-8) * (yy_last > 1e-12)).where((sy_last / (yy_last + 1e-12)).clip(1e-4, 1e4), 1.0)
            r = gamma * q
            for idx in range(m_hist):
                r = r + s_hist_buf[idx] * (alphas[m_hist - 1 - idx] - rho_hist_buf[idx] * _dot(y_hist_buf[idx], r))

            descent_dir = -r * mask_buf
            g_dot_d = _dot(g_buf, descent_dir)
            descent_dir = (((g_dot_d >= 0.0) + (g_dot_d != g_dot_d)) > 0).where(-g_buf * mask_buf, descent_dir)
            max_disp = (
                (descent_dir * descent_dir).sum(axis=-1, keepdim=True).maximum(1e-12).sqrt().max(axis=1, keepdim=True)
            )
            descent_dir = descent_dir * (eff_max_step / max_disp.maximum(1e-6)).minimum(1.0)
            g_dot_d = _dot(g_buf, descent_dir)

            step_sizes = Tensor.full((B, 1, 1), lr_init, dtype=dtypes.float32)
            accepted, accepted_x, best_x, best_u = conv_buf > 0.5, x_buf, x_buf, u_buf
            for _ in range(max_ls):
                x_trial = x_buf + (step_sizes * descent_dir * active)
                u_trial = energy_fn(x_trial).reshape(B)
                u_fin = _is_finite(u_trial)
                newly_acc = (
                    u_fin
                    * (u_trial <= u_buf + c1 * step_sizes.reshape(B) * g_dot_d.reshape(B))
                    * accepted.logical_not()
                )
                accepted_x = newly_acc.reshape(B, 1, 1).where(x_trial, accepted_x)
                accepted = (accepted + newly_acc) > 0
                improved = u_fin * (u_trial < best_u) * (conv_buf < 0.5)
                best_u, best_x = improved.where(u_trial, best_u), improved.reshape(B, 1, 1).where(x_trial, best_x)
                step_sizes = accepted.reshape(B, 1, 1).where(step_sizes, step_sizes * bt)

            x_next = (active > 0.5).where(accepted.reshape(B, 1, 1).where(accepted_x, best_x), x_buf)
            if use_decoupled_forces:
                x_next = x_next.realize()

            u_next, g_next, fin_next = _eval_u_and_g(x_next)
            rms_next = (_dot(g_next, g_next) / n_real_buf).sqrt().reshape(B)
            conv_next = (fin_next * (rms_next < grad_tol)).cast(dtypes.float32)
            fin_3d = fin_next.reshape(B, 1, 1)
            x_safe, u_safe = fin_3d.where(x_next, x_buf), fin_next.where(u_next, u_buf)
            g_safe, rms_safe = fin_3d.where(g_next, g_buf), fin_next.where(rms_next, rms_buf)
            conv_safe = fin_next.where(conv_next, conv_buf)

            s_k, y_k = (x_safe - x_buf) * mask_buf, (g_safe - g_buf) * mask_buf
            sy_k = _dot(s_k, y_k)
            valid_curv = (sy_k > 1e-8) * (active > 0.5) * fin_3d
            rho_k = valid_curv.where(1.0 / (sy_k + 1e-12), 0.0)
            stalled = (active > 0.5) * (s_k.abs().max(axis=(-2, -1), keepdim=True) <= 1e-12)
            keep_hist = (1.0 - stalled.cast(dtypes.float32)).reshape(1, B, 1, 1)

            assigns = [
                x_buf.assign(x_safe.detach()),
                u_buf.assign(u_safe.detach()),
                g_buf.assign(g_safe.detach()),
                rms_buf.assign(rms_safe.detach()),
                conv_buf.assign(conv_safe.detach()),
                s_hist_buf.assign(_roll_hist(s_hist_buf, valid_curv.where(s_k, 0.0), keep_hist, m_hist).detach()),
                y_hist_buf.assign(_roll_hist(y_hist_buf, valid_curv.where(y_k, 0.0), keep_hist, m_hist).detach()),
                rho_hist_buf.assign(_roll_hist(rho_hist_buf, rho_k, keep_hist, m_hist).detach()),
            ]
            if return_snaps:
                u_snap, c_snap = u_safe.detach().clone(), conv_safe.min().detach()
                Tensor.realize(*assigns, u_snap, c_snap)
                return u_snap, c_snap
            Tensor.realize(*assigns)
            return u_buf, conv_buf

        def _block_fn() -> Tuple[Tensor, Tensor]:
            snaps = [_one_lbfgs_step(return_snaps=True) for _ in range(_LBFGS_SYNC_BLOCK)]
            u_stack, c_stack = Tensor.stack(*(s[0] for s in snaps), dim=0), Tensor.stack(*(s[1] for s in snaps), dim=0)
            Tensor.realize(u_stack, c_stack)
            return u_stack, c_stack

        runner = _LBFGSRunner(
            energy_fn=energy_fn,
            x_buf=x_buf,
            u_buf=u_buf,
            g_buf=g_buf,
            mask_buf=mask_buf,
            n_real_buf=n_real_buf,
            conv_buf=conv_buf,
            rms_buf=rms_buf,
            init_fn=TinyJit(_init_fn) if self.use_jit else _init_fn,
            step_fn=TinyJit(_one_lbfgs_step) if self.use_jit else _one_lbfgs_step,
            block_fn=TinyJit(_block_fn) if self.use_jit else _block_fn,
        )
        if len(self._runner_cache) >= 8:
            self._runner_cache.clear()
        self._runner_cache[key] = runner
        return runner

    def minimize(
        self,
        energy_fn: Callable[[Tensor], Tensor],
        x_init: Union[np.ndarray, Tensor],
        atom_mask: Optional[Union[np.ndarray, Tensor]] = None,
    ) -> LBFGSResult:
        """Executes batched L-BFGS geometry optimization purely on-device with amortized syncs."""
        x_arr = (x_init.numpy() if isinstance(x_init, Tensor) else np.asarray(x_init)).astype(np.float32, copy=True)
        x_arr = x_arr[np.newaxis, ...] if x_arr.ndim == 2 else x_arr
        B, N, D = x_arr.shape
        if atom_mask is not None:
            mask_2d = (atom_mask.numpy() if isinstance(atom_mask, Tensor) else np.asarray(atom_mask)).astype(np.float32)
            mask_2d = mask_2d[np.newaxis, ...] if mask_2d.ndim == 1 else mask_2d
        else:
            mask_2d = np.ones((B, N), dtype=np.float32)

        runner = self._get_or_build_runner(energy_fn, B, N, D)
        Tensor.realize(
            runner.x_buf.assign(Tensor(x_arr, dtype=dtypes.float32)),
            runner.mask_buf.assign(Tensor(mask_2d[:, :, np.newaxis], dtype=dtypes.float32)),
            runner.n_real_buf.assign(
                Tensor(np.maximum(1.0, mask_2d.sum(axis=-1)).reshape(B, 1, 1).astype(np.float32), dtype=dtypes.float32)
            ),
        )

        u0_t, conv0_t, _ = runner.init_fn()
        u_init = u0_t.numpy().copy().astype(np.float32)
        all_converged = bool(np.all(conv0_t.numpy() > 0.5))
        energy_history: List[np.ndarray] = [u_init.copy()]
        total_steps = 0

        if not all_converged:
            n_blocks, rem = divmod(self.max_iter, _LBFGS_SYNC_BLOCK)
            for _ in range(n_blocks):
                u_blk, c_blk = runner.block_fn()
                u_np, c_np = u_blk.numpy(), c_blk.numpy()
                for s_i in range(_LBFGS_SYNC_BLOCK):
                    total_steps += 1
                    energy_history.append(u_np[s_i].copy().astype(np.float32))
                    if float(c_np[s_i]) > 0.5:
                        all_converged = True
                        break
                if all_converged:
                    break
            if not all_converged:
                for _ in range(rem):
                    u_s, c_s = runner.step_fn()
                    total_steps += 1
                    energy_history.append(u_s.numpy().copy().astype(np.float32))
                    if bool(np.all(c_s.numpy() > 0.5)):
                        break

        self._clear_energy_param_grads(energy_fn)
        return LBFGSResult(
            x_relaxed=runner.x_buf.numpy().copy().astype(np.float32),
            final_energies=runner.u_buf.numpy().copy().astype(np.float32),
            initial_energies=u_init,
            iterations_taken=total_steps,
            converged=(runner.conv_buf.numpy() > 0.5).copy(),
            rms_forces=runner.rms_buf.numpy().copy().astype(np.float32),
            energy_history=energy_history,
        )
