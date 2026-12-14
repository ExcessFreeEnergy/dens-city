"""
Shared atomic I/O, thread-local Tinygrad SQLite cache isolation, and tensor/optimizer helpers for dens_city.
Single source of truth eliminating duplicate atomic-write, buffer-prep, and grad-reset boilerplate.
"""

from __future__ import annotations

import contextlib
import functools
import os
import shutil
import sqlite3
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import tinygrad.helpers
from tinygrad import Tensor, dtypes, nn

_TLS_DB = threading.local()
_ORIG_DB_CONNECTION = tinygrad.helpers.db_connection


class _ThreadLocalTinygradDBConnection:
    """Thread-local SQLite compiler cache connection wrapper preventing cross-thread sqlite3.ProgrammingError."""

    def __call__(self) -> sqlite3.Connection | None:
        conn = getattr(_TLS_DB, "conn", None)
        if conn is not None:
            return conn
        cachedb = str(getattr(tinygrad.helpers, "CACHEDB", ""))
        if not cachedb:
            return _ORIG_DB_CONNECTION()
        os.makedirs(os.path.dirname(cachedb), exist_ok=True)
        conn = sqlite3.connect(cachedb, timeout=60, isolation_level="IMMEDIATE", check_same_thread=False)
        with contextlib.suppress(sqlite3.OperationalError):
            conn.execute("PRAGMA journal_mode=WAL").fetchone()
        _TLS_DB.conn = conn
        return conn

    def cache_clear(self) -> None:
        conn = getattr(_TLS_DB, "conn", None)
        if conn is not None:
            conn.close()
            _TLS_DB.conn = None
        if hasattr(_ORIG_DB_CONNECTION, "cache_clear"):
            _ORIG_DB_CONNECTION.cache_clear()

    def cache_info(self) -> functools._CacheInfo:
        has_conn = 1 if getattr(_TLS_DB, "conn", None) is not None else 0
        return functools._CacheInfo(hits=0, misses=0, maxsize=None, currsize=has_conn)


_TLS_DB_CONNECTION = (
    tinygrad.helpers.db_connection
    if isinstance(tinygrad.helpers.db_connection, _ThreadLocalTinygradDBConnection)
    else _ThreadLocalTinygradDBConnection()
)
tinygrad.helpers.db_connection = _TLS_DB_CONNECTION  # type: ignore[assignment]


def init_gpu_worker_sqlite() -> None:
    """Reset tinygrad's thread-local SQLite connection on worker thread startup so it binds lazily to the worker thread."""
    _TLS_DB_CONNECTION.cache_clear()


def close_gpu_worker_sqlite() -> None:
    """Close and clear tinygrad's cached SQLite connection on a dedicated GPU worker thread."""
    _TLS_DB_CONNECTION.cache_clear()


def _stage_atomic_temp(target: Path, content: str) -> str:
    """Create, write, flush, and fsync a same-directory temp file ready for `os.replace`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return tmp_name


def atomic_write_text(path: Union[Path, str], content: str) -> Path:
    """Atomically write UTF-8 text via a same-directory temp file, fsync, and `os.replace`."""
    target = Path(path)
    tmp_name = _stage_atomic_temp(target, content)
    try:
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def _atomic_temp_replace(target: Path, suffix: str, writer: Callable[[str], None]) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=suffix, dir=str(target.parent))
    os.close(fd)
    try:
        writer(tmp_name)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def atomic_save_npz(path: Union[str, Path], arrays: Dict[str, Any], *, compressed: bool = False) -> Path:
    """Writes a NumPy .npz archive atomically via a same-directory temporary file and os.replace."""
    saver = np.savez_compressed if compressed else np.savez
    return _atomic_temp_replace(Path(path), ".npz", lambda p: saver(p, **arrays))


def atomic_save_npy(path: Union[str, Path], array: np.ndarray) -> Path:
    """Writes a NumPy .npy array atomically via a same-directory temporary file and os.replace."""
    return _atomic_temp_replace(Path(path), ".npy", lambda p: np.save(p, array))


def atomic_copy_file(src: Union[str, Path], dst: Union[str, Path]) -> Path:
    """Copies a file atomically via a same-directory temporary file and os.replace."""
    return _atomic_temp_replace(Path(dst), ".tmp", lambda p: shutil.copy2(src, p))


def clone_owned(t: Tensor) -> Tensor:
    """Returns a dedicated float32 buffer copy disconnected from caller storage."""
    return t.cast(dtypes.float32).clone()


def clear_param_grads(model: Any) -> None:
    """Detaches parameter gradient buffers on a Tinygrad model after inference force extraction."""
    if model is not None:
        for p in nn.state.get_parameters(model):
            p.grad = None


def ensure_jit_input(t: Tensor) -> Tensor:
    """Normalizes views/unrealized tensors to canonical realized BUFFER identity."""
    u = t.uop
    if u.has_buffer_identity() and u.base.realized is not None:
        return t
    r = t.realize()
    if r.uop.has_buffer_identity() and r.uop.base.realized is not None:
        return r
    return r.clone().realize()


def prepare_out_buf(out: Optional[Tensor], shape: Tuple[int, ...], dtype: Any = dtypes.float32) -> Tensor:
    """Returns a valid allocated canonical-buffer output tensor, reusing caller `out` when safe."""
    if out is not None and out.shape == shape and out.dtype == dtype and out.uop.has_buffer_identity():
        if out.uop.base.realized is None and out.uop.base.op.name == "BUFFER":
            out.uop.base.buffer.allocate()
        return out
    buf = Tensor.empty(*shape, dtype=dtype)
    buf.uop.buffer.allocate()
    return buf


def reset_optimizer_state(opt: Any, *, realize: bool = True) -> list[Tensor]:
    """
    Resets Tinygrad Adam/LAMB/SGD/Muon momentum, variance, and bias-correction buffers in-place.
    Returns the list of assigned tensors so callers can batch them into a single Tensor.realize().
    """
    if opt is None:
        return []
    pending: list[Tensor] = []
    for attr in ("m", "v", "b"):
        bufs = getattr(opt, attr, None)
        if bufs is not None:
            for buf in bufs:
                pending.append(buf.assign(Tensor.zeros_like(buf)))
    for attr in ("b1_t", "b2_t"):
        buf = getattr(opt, attr, None)
        if isinstance(buf, Tensor):
            pending.append(buf.assign(Tensor.ones_like(buf)))
    if hasattr(opt, "t"):
        if isinstance(opt.t, Tensor):
            pending.append(opt.t.assign(Tensor.zeros_like(opt.t)))
        else:
            opt.t = 0
    if realize and pending:
        Tensor.realize(*pending)
    return pending


def realize_optimizer_state(opt: Any) -> None:
    """Materializes freshly constructed optimizer buffers once so subsequent resets share one UOp graph."""
    if opt is None:
        return
    bufs: list[Tensor] = []
    for attr in ("m", "v", "b"):
        if (seq := getattr(opt, attr, None)) is not None:
            bufs.extend(seq)
    for attr in ("b1_t", "b2_t", "t"):
        if isinstance(buf := getattr(opt, attr, None), Tensor):
            bufs.append(buf)
    if bufs:
        Tensor.realize(*bufs)
