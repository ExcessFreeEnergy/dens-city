"""
Boltzmann Generator: Deep Normalizing Flows trained on the exact Microscopic Hamiltonian
via variational Reverse Kullback-Leibler (KL) divergence minimization, Maximum Likelihood,
exact importance reweighting, and Latent-Space Metropolis-Hastings in pure tinygrad.
"""

from __future__ import annotations

import inspect
import math
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union, overload

import numpy as np
from tinygrad import Tensor, TinyJit, dtypes, nn
from tinygrad.helpers import Context, getenv, trange

from dens_city.boltzmann.bijectors import FlowForward, NormalizingFlow
from dens_city.boltzmann.prior import CDFTBaseDistribution
from dens_city.runtime_helpers import (
    clear_param_grads,
    clone_owned,
    ensure_jit_input,
    prepare_out_buf,
    realize_optimizer_state,
    reset_optimizer_state,
)

_BG_BLOCK_STEPS = 5


@contextmanager
def _training_mode(enabled: bool) -> Iterator[None]:
    prev = Tensor.training
    Tensor.training = enabled
    try:
        yield
    finally:
        Tensor.training = prev


class BoltzmannGenerator:
    """Learns p(x) ~ exp(-beta * U(x)) by training an invertible NormalizingFlow on U(x)."""

    def __init__(
        self,
        flow: NormalizingFlow,
        energy_fn: Callable[[Tensor], Tensor],
        prior: Optional[CDFTBaseDistribution] = None,
        temperature_k: float = 300.0,
        learning_rate: float = 0.01,
        batch_size: int = 512,
        w_torsion: float = 0.0,
        dihedral_quadruplets: Optional[Union[List[Tuple[int, int, int, int]], Tensor]] = None,
    ):
        temp_val = float(temperature_k)
        if not math.isfinite(temp_val) or temp_val <= 0.0:
            raise ValueError(f"temperature_k must be a positive finite float in Kelvin, got {temperature_k}")

        self.flow, self.energy_fn, self.prior = flow, energy_fn, prior
        self.temperature_k, self.dim, self.w_torsion = temp_val, flow.dim, float(w_torsion)
        self.w_tor = Tensor([self.w_torsion], dtype=dtypes.float32).realize()
        self._energy_accepts_regularize = self._check_energy_accepts_regularize(energy_fn)

        self.batch: Any = None
        self.is_batched_generator = False
        self.beta = Tensor([1.0 / max(1e-6, self.temperature_k)], dtype=dtypes.float32)
        self.molecule_mask: Optional[Tensor] = None
        self.batch_size, self.dihedral_quadruplets = int(batch_size), None

        init_bufs, _ = self._bind_energy_context(energy_fn, batch_size=batch_size, explicit_quads=dihedral_quadruplets)
        params = nn.state.get_parameters(self.flow)
        if init_bufs or params:
            Tensor.realize(*init_bufs, *params)

        self.origin_pool = self._build_prior_pool(self.batch_size)
        opt_type = nn.optim.Muon if getenv("MUON") else nn.optim.SGD if getenv("SGD") else nn.optim.Adam
        self.opt = opt_type(params, lr=learning_rate) if params else None
        realize_optimizer_state(self.opt)
        self.train_step: Optional[TinyJit] = TinyJit(self._train_step)
        self.train_block: Optional[TinyJit] = TinyJit(self._train_block)
        self._mcmc_jit_cache: Dict[Tuple[int, bool, bool], Dict[str, Any]] = {}
        self._ensemble_jit_cache: Dict[Tuple[int, bool, bool], Dict[str, Any]] = {}

    @staticmethod
    def _check_energy_accepts_regularize(fn: Callable[..., Any]) -> bool:
        try:
            return "regularize" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False

    def _resolve_dihedrals(
        self,
        energy_fn: Callable[..., Any],
        explicit_quads: Optional[Union[List[Tuple[int, int, int, int]], Tensor]] = None,
    ) -> Optional[Tensor]:
        if explicit_quads is not None and len(explicit_quads) > 0:
            return (
                explicit_quads.clone()
                if isinstance(explicit_quads, Tensor)
                else Tensor(explicit_quads, dtype=dtypes.int32)
            )
        mat_quads = getattr(getattr(energy_fn, "material", None), "dihedral_quadruplets", None)
        return Tensor(mat_quads, dtype=dtypes.int32) if mat_quads else None

    def _bind_energy_context(
        self,
        energy_fn: Callable[..., Any],
        *,
        batch_size: Optional[int] = None,
        explicit_quads: Optional[Union[List[Tuple[int, int, int, int]], Tensor]] = None,
    ) -> Tuple[List[Tensor], bool]:
        """Binds energy_fn, cloned batch state, and dihedral quadruplets; returns (pending_bufs, invalidate_jit)."""
        invalidate = energy_fn is not self.energy_fn
        was_batched = self.is_batched_generator
        self.energy_fn = energy_fn
        self._energy_accepts_regularize = self._check_energy_accepts_regularize(energy_fn)
        self.batch = getattr(energy_fn, "batch", None)
        self.is_batched_generator = self.batch is not None
        pending: List[Tensor] = []

        if explicit_quads is not None or self.dihedral_quadruplets is None or batch_size is None:
            dq = self._resolve_dihedrals(energy_fn, explicit_quads)
            if dq is not None and self.dihedral_quadruplets is not None and self.dihedral_quadruplets.shape == dq.shape:
                pending.append(self.dihedral_quadruplets.assign(dq))
            elif dq is not self.dihedral_quadruplets:
                self.dihedral_quadruplets = dq
                if dq is not None:
                    pending.append(dq)
                invalidate = True

        if self.is_batched_generator:
            for attr in ("beta", "molecule_mask"):
                src = clone_owned(getattr(self.batch, attr))
                cur = getattr(self, attr, None)
                if cur is not None and cur.shape == src.shape:
                    pending.append(cur.assign(src))
                else:
                    setattr(self, attr, src)
                    pending.append(src)
                    invalidate = True
            if self.batch_size != int(self.batch.batch_size):
                self.batch_size, invalidate = int(self.batch.batch_size), True
        else:
            if batch_size is not None:
                self.batch_size = int(batch_size)
            if was_batched or self.molecule_mask is not None or batch_size is not None:
                self.beta = Tensor([1.0 / max(1e-6, self.temperature_k)], dtype=dtypes.float32)
                pending.append(self.beta)
                self.molecule_mask = None
                invalidate = invalidate or was_batched

        return pending, invalidate

    def _eval_raw_energy(self, x: Tensor) -> Tensor:
        """Evaluates unregularized physical energy U(x) for exact MCMC / importance reweighting."""
        return self.energy_fn(x, regularize=False) if self._energy_accepts_regularize else self.energy_fn(x)  # type: ignore[call-arg]

    def _build_prior_pool(self, batch_size: int) -> Optional[Tensor]:
        if self.prior is None:
            return None
        z_pool, orig_pool = self.flow.sample_latent(max(4096, batch_size * 16), prior=self.prior)
        return (orig_pool if orig_pool is not None else z_pool).realize()

    def _slice_real_atoms(self, coords: Tensor, return_all_pad: bool) -> Tensor:
        n_real = getattr(self.energy_fn, "n_real_particles", None)
        n_pad = getattr(self.energy_fn, "n_particles", None)
        if (
            not return_all_pad
            and n_real is not None
            and n_pad is not None
            and n_pad > n_real
            and len(coords.shape) == 3
            and n_real < coords.shape[1]
        ):
            return coords[:, :n_real, :]
        return coords

    def _forward_transform(self, z: Tensor, origin: Optional[Tensor] = None) -> FlowForward:
        return self.flow.forward_eval(
            z,
            prior=self.prior,
            origin=origin,
            dihedral_quadruplets=self.dihedral_quadruplets,
            compute_torsion=(self.w_torsion > 0.0),
        )

    def _reduce_batch_loss(self, loss_batch: Tensor) -> Tensor:
        if self.is_batched_generator and self.molecule_mask is not None:
            return (loss_batch * self.molecule_mask).sum() / self.molecule_mask.sum().maximum(1.0)
        return loss_batch.mean()

    def _assemble_kl_loss(self, u: Tensor, tf: FlowForward, *, detach_terms: bool = False) -> Tensor:
        log_pz = tf.log_pz.detach() if detach_terms else tf.log_pz
        log_det = tf.log_det.detach() if detach_terms else tf.log_det
        loss_batch = self.beta * (u.detach() if detach_terms else u) + log_pz - log_det
        if tf.u_aux is not None:
            loss_batch = loss_batch + (tf.u_aux.detach() if detach_terms else tf.u_aux)
        if tf.j_tor is not None:
            j_term = self.w_tor * tf.j_tor
            loss_batch = loss_batch + (j_term.detach() if detach_terms else j_term)
        return self._reduce_batch_loss(loss_batch)

    def compute_loss(self, z: Tensor, origin: Optional[Tensor] = None) -> Tensor:
        """Evaluates variational Reverse KL Divergence loss L(theta) = E[beta U(x) + log p_z - log |det J| + ...]."""
        tf = self._forward_transform(z, origin=origin)
        return self._assemble_kl_loss(self.energy_fn(tf.x), tf)

    def compute_ml_loss(self, x: Tensor) -> Tensor:
        """Evaluates Maximum Likelihood (Training by Example) loss E[-log q_theta(x)]."""
        return (-self.flow.log_prob(x, prior=self.prior)).mean()

    def compute_importance_weights(self, z: Tensor, origin: Optional[Tensor] = None) -> Tuple[Tensor, Tensor, Tensor]:
        """Computes exact normalized Boltzmann importance weights: (coords, normalized_weights, raw_energies)."""
        tf = self._forward_transform(z, origin=origin)
        u_raw = self._eval_raw_energy(tf.x)
        log_w = -self.beta * u_raw + tf.log_det - tf.log_pz - (tf.u_aux if tf.u_aux is not None else 0.0)
        w_unnorm = (log_w - log_w.max()).exp()
        return tf.x, w_unnorm / w_unnorm.sum().maximum(1e-12), u_raw

    def _compute_step_loss(self, z: Tensor, origin: Optional[Tensor] = None) -> Tensor:
        """Evaluates step loss using detached conservative force surrogate when energy_fn provides compute_forces."""
        tf = self._forward_transform(z, origin=origin)
        compute_forces = getattr(self.energy_fn, "compute_forces", None)
        if callable(compute_forces):
            u_val, forces = compute_forces(tf.x.detach())
            forces_det = forces.detach()
            work = (forces_det * tf.x).sum(axis=(-1, -2)) if len(tf.x.shape) == 3 else (forces_det * tf.x).sum(axis=-1)
            loss_surr = self._assemble_kl_loss(-work, tf, detach_terms=False)
            loss_exact = self._assemble_kl_loss(u_val, tf, detach_terms=True)
            return loss_surr - loss_surr.detach() + loss_exact.detach()
        return self._assemble_kl_loss(self.energy_fn(tf.x), tf)

    def _single_step_loss(self, origin_pool: Optional[Tensor] = None) -> Tensor:
        z, origin = self.flow.sample_latent(self.batch_size, pool=origin_pool)
        return self._compute_step_loss(z, origin=origin)

    @Context(TRAINING=1)
    def _train_step(self, origin_pool: Optional[Tensor] = None) -> Tensor:
        with _training_mode(True):
            if self.opt is not None:
                self.opt.zero_grad()
            loss = self._single_step_loss(origin_pool)
            if self.opt is not None:
                loss.backward()
                return loss.realize(*self.opt.schedule_step())
            return loss.realize()

    @Context(TRAINING=1)
    def _train_block(self, origin_pool: Optional[Tensor] = None) -> Tensor:
        with _training_mode(True):
            step_losses = []
            for _ in range(_BG_BLOCK_STEPS):
                if self.opt is not None:
                    self.opt.zero_grad()
                loss = self._single_step_loss(origin_pool)
                if self.opt is not None:
                    loss.backward()
                    Tensor.realize(loss, *self.opt.schedule_step())
                else:
                    loss.realize()
                step_losses.append(loss)
            return Tensor.stack(*step_losses).realize()

    def reset_parameters(self, energy_fn: Optional[Callable[[Tensor], Tensor]] = None) -> None:
        """Re-initializes flow weights and optimizer state in-place; invalidates JIT graphs if context changes."""
        rng = np.random.default_rng()
        pending: List[Tensor] = []
        for p in nn.state.get_parameters(self.flow):
            if len(p.shape) >= 2:
                bound = math.sqrt(6.0 / (1.0 + 0.01**2) / max(1, math.prod(p.shape[1:])))
                fresh = Tensor(rng.uniform(-bound, bound, size=p.shape).astype(np.float32), dtype=p.dtype)
            else:
                fresh = Tensor(np.zeros(p.shape, dtype=np.float32), dtype=p.dtype)
            pending.append(p.assign(fresh))
            p.grad = None
        pending.extend(reset_optimizer_state(self.opt, realize=False))

        invalidate_jit = False
        if energy_fn is not None:
            ctx_bufs, invalidate_jit = self._bind_energy_context(energy_fn)
            pending.extend(ctx_bufs)

        if pending:
            Tensor.realize(*pending)
        if invalidate_jit:
            self.train_step = self.train_block = None
            self._mcmc_jit_cache.clear()
            self._ensemble_jit_cache.clear()

    def train(
        self,
        steps: int = 100,
        batch_size: int = 512,
        verbose: bool = False,
        early_stopping: bool = True,
        min_steps: int = 12,
        patience: int = 3,
        tol: float = 5e-4,
    ) -> List[float]:
        """Trains the Boltzmann generator with amortized block CPU syncs and patience-based early stopping."""
        target_bs = int(self.batch.batch_size) if self.is_batched_generator else int(batch_size)
        if self.train_step is None or self.train_block is None or self.batch_size != target_bs:
            self.batch_size = target_bs
            if self.prior is not None and (self.origin_pool is None or self.origin_pool.shape[0] < self.batch_size):
                self.origin_pool = self._build_prior_pool(self.batch_size)
            self.train_step, self.train_block = TinyJit(self._train_step), TinyJit(self._train_block)

        losses: List[float] = []
        small_changes, stopped = 0, False
        n_blocks, rem = divmod(steps, _BG_BLOCK_STEPS)
        iterator = trange(n_blocks) if (verbose and n_blocks > 0) else range(n_blocks)

        def _record(loss_val: float) -> bool:
            nonlocal small_changes
            losses.append(loss_val)
            if early_stopping and len(losses) - 1 >= min_steps and len(losses) >= 2:
                if abs(loss_val - losses[-2]) / max(1.0, abs(loss_val)) < tol:
                    small_changes += 1
                    return small_changes >= patience
                small_changes = 0
            return False

        for b_idx in iterator:
            block_t = self.train_block(self.origin_pool) if self.origin_pool is not None else self.train_block()
            for v in block_t.numpy().tolist():
                if _record(float(v)):
                    stopped = True
                    break
            if verbose and hasattr(iterator, "set_description") and (b_idx % 4 == 0 or b_idx == n_blocks - 1):
                iterator.set_description(f"KL Loss: {losses[-1]:8.4f}")
            if stopped:
                break

        if not stopped:
            for _ in range(rem):
                loss = self.train_step(self.origin_pool) if self.origin_pool is not None else self.train_step()
                if _record(float(loss.item())):
                    break

        clear_param_grads(getattr(self.energy_fn, "egnn_ff", None))
        return losses

    def _sample_batch(self, n_samples: int, origin: Optional[Tensor] = None) -> Tensor:
        z, orig = self.flow.sample_latent(n_samples, prior=self.prior, origin=origin)
        return self._forward_transform(z, origin=orig).x

    def _get_mcmc_state_and_jit(self, B: int, origin_given: bool, has_prior_origin: bool) -> Dict[str, Any]:
        """Returns persistent device buffers and @TinyJit init/step/out runners for MCMC."""
        key = (B, origin_given, has_prior_origin)
        if (cached := self._mcmc_jit_cache.get(key)) is not None:
            return cached

        with _training_mode(False):
            z_probe, orig_probe = self.flow.sample_latent(B, prior=self.prior)
            x_probe = self._forward_transform(z_probe, origin=orig_probe).x
            x_shape = tuple(x_probe.shape)
            orig_shape = (B, 3) if (origin_given or orig_probe is not None) else None

        z_buf, x_buf = Tensor.zeros(B, self.dim, dtype=dtypes.float32), Tensor.zeros(*x_shape, dtype=dtypes.float32)
        e_buf, u_buf = Tensor.zeros(B, dtype=dtypes.float32), Tensor.zeros(B, dtype=dtypes.float32)
        acc_buf, step_size_buf, u_init_mean_buf = (Tensor.zeros(1, dtype=dtypes.float32) for _ in range(3))
        orig_buf = Tensor.zeros(*orig_shape, dtype=dtypes.float32) if orig_shape is not None else None
        bufs = [z_buf, x_buf, e_buf, u_buf, acc_buf, step_size_buf, u_init_mean_buf] + (
            [orig_buf] if orig_buf is not None else []
        )
        Tensor.realize(*bufs)

        @TinyJit
        def _init_jit(step_sz_t: Tensor, *opt_orig: Tensor) -> None:
            orig_in = opt_orig[0].reshape(B, 3) if origin_given else None
            z_init, orig_init = self.flow.sample_latent(B, prior=self.prior, origin=orig_in)
            tf_init = self._forward_transform(z_init, origin=orig_init)
            u_init = self._eval_raw_energy(tf_init.x)
            e_init = self.beta * u_init - tf_init.log_det + (tf_init.u_aux if tf_init.u_aux is not None else 0.0)
            assigns = [
                z_buf.assign(z_init.reshape(B, self.dim)),
                x_buf.assign(tf_init.x),
                e_buf.assign(e_init.reshape(B)),
                u_buf.assign(u_init.reshape(B)),
                acc_buf.assign(Tensor.zeros(1, dtype=dtypes.float32)),
                step_size_buf.assign(step_sz_t),
                u_init_mean_buf.assign(u_init.mean().reshape(1)),
            ]
            if orig_init is not None and orig_buf is not None:
                assigns.append(orig_buf.assign(orig_init))
            Tensor.realize(*assigns)

        @TinyJit
        def _mcmc_step() -> None:
            z_prop = z_buf + step_size_buf * Tensor.randn(B, self.dim)
            tf_prop = self._forward_transform(z_prop, origin=orig_buf)
            u_prop = self._eval_raw_energy(tf_prop.x)
            e_prop = self.beta * u_prop - tf_prop.log_det + (tf_prop.u_aux if tf_prop.u_aux is not None else 0.0)
            accept_mask = ((e_prop - e_prop) == 0.0) & (Tensor.rand(B) < (-(e_prop - e_buf)).minimum(0.0).exp())
            mask_z = accept_mask.reshape(B, *([1] * (len(z_buf.shape) - 1)))
            mask_x = accept_mask.reshape(B, *([1] * (len(x_buf.shape) - 1)))
            Tensor.realize(
                z_buf.assign(mask_z.where(z_prop, z_buf)),
                x_buf.assign(mask_x.where(tf_prop.x, x_buf)),
                e_buf.assign(accept_mask.where(e_prop, e_buf)),
                u_buf.assign(accept_mask.where(u_prop, u_buf)),
                acc_buf.assign(acc_buf + accept_mask.float().sum().reshape(1)),
            )

        out_real_shape = tuple(self._slice_real_atoms(x_buf, return_all_pad=False).shape)

        @TinyJit
        def _copy_out_real(out_buf: Tensor) -> None:
            out_buf.assign(self._slice_real_atoms(x_buf, return_all_pad=False)).realize()

        @TinyJit
        def _copy_out_pad(out_buf: Tensor) -> None:
            out_buf.assign(x_buf).realize()

        @TinyJit
        def _stats_jit(stats_out: Tensor) -> None:
            stats_out.assign(Tensor.cat(u_init_mean_buf, u_buf.mean().reshape(1), acc_buf, dim=0)).realize()

        entry = {
            "x_shape": x_shape,
            "out_real_shape": out_real_shape,
            "u_buf": u_buf,
            "acc_buf": acc_buf,
            "u_init_mean_buf": u_init_mean_buf,
            "step_sz_t": Tensor([0.0], dtype=dtypes.float32).realize(),
            "last_step_size": None,
            "init_jit": _init_jit,
            "step_jit": _mcmc_step,
            "out_jit_real": _copy_out_real,
            "out_jit_pad": _copy_out_pad,
            "stats_jit": _stats_jit,
        }
        if len(self._mcmc_jit_cache) >= 8:
            self._mcmc_jit_cache.clear()
        self._mcmc_jit_cache[key] = entry
        return entry

    def _run_mcmc_batch(
        self,
        n_samples: int,
        mcmc_steps: int,
        mcmc_step_size: float,
        origin: Optional[Tensor],
        return_all_pad: bool,
    ) -> Tuple[Tensor, Optional[Dict[str, Any]], float]:
        """Runs batched latent-space MH relaxation; returns (x_out_batched, state_or_None, zero_step_u_mean)."""
        with _training_mode(False):
            B, step_size = int(n_samples), float(mcmc_step_size)
            if mcmc_steps <= 0 or self.dim == 0:
                z_init, orig_init = self.flow.sample_latent(B, prior=self.prior, origin=origin)
                x_init = self._forward_transform(z_init, origin=orig_init).x
                u_mean_t = self._eval_raw_energy(x_init).mean()
                out = self._slice_real_atoms(x_init, return_all_pad=return_all_pad)
                Tensor.realize(out, u_mean_t)
                return out, None, float(u_mean_t.item())

            origin_given = origin is not None
            st = self._get_mcmc_state_and_jit(B, origin_given, self.prior is not None)
            if st["last_step_size"] != step_size:
                st["step_sz_t"].assign(Tensor([step_size], dtype=dtypes.float32)).realize()
                st["last_step_size"] = step_size
            if origin is not None:
                st["init_jit"](st["step_sz_t"], ensure_jit_input(origin.reshape(B, 3).cast(dtypes.float32)))
            else:
                st["init_jit"](st["step_sz_t"])

            step_jit = st["step_jit"]
            for _ in range(mcmc_steps):
                step_jit()

            out_shape = st["x_shape"] if return_all_pad else st["out_real_shape"]
            x_out = prepare_out_buf(None, out_shape, dtypes.float32)
            st["out_jit_pad" if return_all_pad else "out_jit_real"](x_out)
            return x_out, st, 0.0

    @overload
    def sample_relaxed(
        self,
        n_samples: int = 1,
        mcmc_steps: int = 5,
        mcmc_step_size: float = 0.1,
        origin: Optional[Tensor] = None,
        return_all_pad: bool = False,
        return_stats: bool = False,
    ) -> Tensor: ...

    @overload
    def sample_relaxed(
        self,
        n_samples: int = 1,
        mcmc_steps: int = 5,
        mcmc_step_size: float = 0.1,
        origin: Optional[Tensor] = None,
        return_all_pad: bool = False,
        *,
        return_stats: bool,
    ) -> Union[Tensor, Tuple[Tensor, Dict[str, float]]]: ...

    def sample_relaxed(
        self,
        n_samples: int = 1,
        mcmc_steps: int = 5,
        mcmc_step_size: float = 0.1,
        origin: Optional[Tensor] = None,
        return_all_pad: bool = False,
        return_stats: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Dict[str, float]]]:
        """Relaxes generated configurations via JIT-compiled Vectorized Latent-Space Metropolis-Hastings MC."""
        x_b, st, u_zero_mean = self._run_mcmc_batch(n_samples, mcmc_steps, mcmc_step_size, origin, return_all_pad)
        out = x_b if n_samples > 1 else x_b.squeeze(0)
        if not return_stats:
            return out
        if st is None:
            return out, {
                "initial_energy_mean": u_zero_mean,
                "final_energy_mean": u_zero_mean,
                "acceptance_rate": 1.0,
                "mcmc_steps": 0,
                "mcmc_step_size": mcmc_step_size,
            }
        stats_out = prepare_out_buf(None, (3,), dtypes.float32)
        st["stats_jit"](stats_out)
        u_init_m, u_final_m, total_acc = (float(v) for v in stats_out.numpy().tolist())
        return out, {
            "initial_energy_mean": u_init_m,
            "final_energy_mean": u_final_m,
            "acceptance_rate": total_acc / max(1, int(n_samples) * mcmc_steps),
            "mcmc_steps": mcmc_steps,
            "mcmc_step_size": mcmc_step_size,
        }

    def sample(
        self,
        n_samples: int = 1,
        return_all_pad: bool = False,
        mcmc_steps: int = 0,
        mcmc_step_size: float = 0.1,
        origin: Optional[Tensor] = None,
    ) -> Tensor:
        """Draws equilibrium configurations from the trained Boltzmann generator."""
        if mcmc_steps > 0:
            x_b, _, _ = self._run_mcmc_batch(n_samples, mcmc_steps, mcmc_step_size, origin, return_all_pad)
            return x_b if n_samples > 1 else x_b.squeeze(0)
        with _training_mode(False):
            out = self._slice_real_atoms(self._sample_batch(n_samples, origin=origin), return_all_pad=return_all_pad)
            return (out if n_samples > 1 else out.squeeze(0)).realize()

    def sample_coords(self, n_samples: int = 1) -> np.ndarray:
        """Fast single-pass conformer coordinate sampling directly from flow without evaluating energy."""
        with _training_mode(False):
            return self._sample_batch(n_samples).realize().numpy()

    def log_prob(self, x: Tensor, *, realize: bool = True) -> Tensor:
        """Evaluates exact generated density log q_theta(x) = log p_z(f^{-1}(x)) + log |det J_{f^{-1}}(x)|."""
        lp = self.flow.log_prob(x, prior=self.prior)
        return lp.realize() if realize else lp

    def compute_log_likelihood(self, z: Tensor, origin: Optional[Tensor] = None) -> Tuple[Tensor, Tensor, Tensor]:
        """Evaluates coordinates x, log density log p_X(x), and microscopic energy U(x)."""
        tf = self._forward_transform(z, origin=origin)
        return tf.x, tf.log_pz - tf.log_det, self.energy_fn(tf.x)

    def _get_ensemble_runner(self, B: int, with_mcmc: bool) -> Dict[str, Any]:
        key = (B, with_mcmc, self.prior is not None)
        if (cached := self._ensemble_jit_cache.get(key)) is not None:
            return cached

        with _training_mode(False):
            z_probe, orig_probe = self.flow.sample_latent(B, prior=self.prior)
            x_shape = tuple(self._forward_transform(z_probe, origin=orig_probe).x.shape)

        if with_mcmc:

            @TinyJit
            def _eval_mcmc(x_t: Tensor, lp_out: Tensor, u_out: Tensor) -> None:
                u_t, lp_t = self.energy_fn(x_t), self.log_prob(x_t, realize=False)
                Tensor.realize(lp_out.assign(lp_t), u_out.assign(u_t))

            entry: Dict[str, Any] = {"x_shape": x_shape, "eval_jit": _eval_mcmc}
        else:

            @TinyJit
            def _eval_oneshot(x_out: Tensor, lp_out: Tensor, u_out: Tensor) -> None:
                z, orig = self.flow.sample_latent(B, prior=self.prior)
                x_t, lp_t, u_t = self.compute_log_likelihood(z, origin=orig)
                Tensor.realize(x_out.assign(x_t), lp_out.assign(lp_t), u_out.assign(u_t))

            entry = {"x_shape": x_shape, "eval_jit": _eval_oneshot}

        if len(self._ensemble_jit_cache) >= 8:
            self._ensemble_jit_cache.clear()
        self._ensemble_jit_cache[key] = entry
        return entry

    def evaluate_conformer_ensemble(self, n_samples: int = 128, mcmc_steps: int = 0) -> Dict[str, Any]:
        """Samples an ensemble of conformers and computes per-molecule statistics."""
        B = self.batch_size
        all_coords, all_log_px, all_energies = [], [], []
        with _training_mode(False):
            n_batches = max(1, n_samples // B) if n_samples >= B else 1
            runner = self._get_ensemble_runner(B, with_mcmc=(mcmc_steps > 0))
            eval_jit, x_shape = runner["eval_jit"], runner["x_shape"]
            for _ in range(n_batches):
                lp_t = prepare_out_buf(None, (B,), dtypes.float32)
                u_t = prepare_out_buf(None, (B,), dtypes.float32)
                if mcmc_steps > 0:
                    x_t, _, _ = self._run_mcmc_batch(B, mcmc_steps, 0.1, None, True)
                    eval_jit(x_t, lp_t, u_t)
                else:
                    x_t = prepare_out_buf(None, x_shape, dtypes.float32)
                    eval_jit(x_t, lp_t, u_t)
                all_coords.append(x_t.numpy())
                all_log_px.append(lp_t.numpy())
                all_energies.append(u_t.numpy())

        coords_arr, energies_arr, log_px_arr = (
            np.stack(all_coords, axis=0),
            np.stack(all_energies, axis=0),
            np.stack(all_log_px, axis=0),
        )
        return {
            "coords": coords_arr,
            "mean_energy": np.mean(energies_arr, axis=0),
            "var_energy": np.var(energies_arr, axis=0),
            "mean_log_px": np.mean(log_px_arr, axis=0),
            "n_batches": n_batches,
            "batch_size": B,
        }
