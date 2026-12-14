"""
Checkpoint discovery and dataset hydration helpers for EGNN / KRR models.
"""

from __future__ import annotations

import fcntl
import logging
from pathlib import Path
from typing import List, Optional

from dens_city.runtime_helpers import atomic_copy_file
from dens_city.utils.benchmark_dataset import find_repo_root, resolve_external_roots

_logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_NAME = "egnn_charges_trained.npz"
_HYDRATION_FILES = (
    DEFAULT_CHECKPOINT_NAME,
    "krr_residual_weights.npz",
    "krr_residual_weights_recalibrated.npz",
    "krr_residual_weights_universal.npz",
)


def _pkg_checkpoints_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "checkpoints"


def checkpoint_dirs(repo_root: Optional[Path] = None) -> List[Path]:
    """Returns ordered candidate directories for trained EGNN/KRR checkpoints."""
    roots = resolve_external_roots(repo_root or find_repo_root())
    dirs: List[Path] = []
    if repo_root is None:
        dirs.append(Path("data/checkpoints"))
    dirs.extend(r / "data" / "checkpoints" for r in roots)
    dirs.append(_pkg_checkpoints_dir())
    return list(dict.fromkeys(dirs))


def checkpoint_candidates(
    repo_root: Optional[Path] = None,
    filename: str = DEFAULT_CHECKPOINT_NAME,
) -> List[Path]:
    """Returns ordered candidate paths for a default trained checkpoint file."""
    return [d / filename for d in checkpoint_dirs(repo_root)]


def find_default_egnn_checkpoint(repo_root: Optional[Path] = None) -> Optional[Path]:
    """Returns the first existing default EGNN checkpoint path, if present."""
    return next((p for p in checkpoint_candidates(repo_root) if p.exists()), None)


def ensure_egnn_checkpoint_and_data(repo_root: Optional[Path] = None) -> Path:
    """
    Ensures FreeSolv GAFF files, test_data .mol2 structures, and EGNN/KRR trained
    checkpoints exist, hydrating from existing sources, external submodules, or retraining.
    """
    root = repo_root or find_repo_root()
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / ".hydrate.lock").open("w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            checkpoints_dir = data_dir / "checkpoints"
            ckpt_path = checkpoints_dir / DEFAULT_CHECKPOINT_NAME
            krr_ckpt = checkpoints_dir / "krr_residual_weights.npz"
            src_dirs = list(dict.fromkeys([checkpoints_dir, *checkpoint_dirs(repo_root)]))

            fallback_ckpt: Optional[Path] = None
            for fname in _HYDRATION_FILES:
                dst_f = checkpoints_dir / fname
                if dst_f.exists():
                    continue
                for src_dir in src_dirs:
                    candidate = src_dir / fname
                    if candidate.exists() and candidate.resolve() != dst_f.resolve():
                        try:
                            atomic_copy_file(candidate, dst_f)
                        except OSError as exc:
                            _logger.warning("Could not copy checkpoint %s to %s: %s", candidate, dst_f, exc)
                            if fname == DEFAULT_CHECKPOINT_NAME and fallback_ckpt is None:
                                fallback_ckpt = candidate
                        break

            test_data_dir = data_dir / "test_data"
            has_test_data = (test_data_dir / ".hydrated.ok").exists()
            if ckpt_path.exists() and krr_ckpt.exists() and has_test_data:
                return ckpt_path
            if fallback_ckpt is not None and fallback_ckpt.exists() and krr_ckpt.exists() and has_test_data:
                return fallback_ckpt

            checkpoints_dir.mkdir(parents=True, exist_ok=True)

            from dens_city.utils.test_data_generator import (
                generate_test_data,
                verify_and_extract_freesolv,
            )

            mol2_gaff_dir = verify_and_extract_freesolv(root)

            if not has_test_data:
                try:
                    generate_test_data(dest_dir=test_data_dir, populate_entire_freesolv=True, repo_root=root)
                except OSError as exc:
                    _logger.warning("Failed to populate %s: %s", test_data_dir, exc)

            if not ckpt_path.exists() or not krr_ckpt.exists():
                from dens_city.boltzmann.egnn import EGNNForceField
                from dens_city.training import (
                    ChargeTrainingConfig,
                    QuantumChargeTrainer,
                    recalibrate_universal_krr,
                )
                from dens_city.utils.benchmark_dataset import resolve_freesolv_db

                egnn_ff = None
                trained_egnn = False
                if not ckpt_path.exists():
                    db_pickle = resolve_freesolv_db(root)
                    cfg = ChargeTrainingConfig(
                        epochs=1,
                        lr_head=1e-3,
                        batch_size=32,
                        weights_out=str(ckpt_path),
                        mol2_dir=str(mol2_gaff_dir),
                        database_path=str(db_pickle),
                    )
                    trainer = QuantumChargeTrainer(config=cfg)
                    trainer.train()
                    egnn_ff = trainer.ff
                    if not ckpt_path.exists():
                        egnn_ff.save_weights(str(ckpt_path))
                    trained_egnn = True

                if trained_egnn or not krr_ckpt.exists():
                    if trained_egnn and krr_ckpt.exists():
                        krr_ckpt.unlink()
                    if egnn_ff is None:
                        egnn_ff = EGNNForceField(weights_path=ckpt_path, load_default_weights=False)
                    try:
                        recalibrate_universal_krr(save_path=str(krr_ckpt), egnn=egnn_ff, verbose=False)
                    except Exception as exc:
                        _logger.warning("KRR recalibration failed during hydration: %s", exc)

            return ckpt_path
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
