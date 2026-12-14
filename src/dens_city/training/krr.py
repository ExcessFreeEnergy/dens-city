"""
Delta-KRR Residual Fitting, Universal Recalibration, and Pure-GPU RBF Inference.
Composable stages for standardization, feature deduplication, float64 Cholesky fitting,
Sherman-Morrison LOOCV extraction, and 512D SIMD-aligned tinygrad inference.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from tinygrad import Context, Tensor, TinyJit, dtypes

from dens_city.runtime_helpers import atomic_save_npz
from dens_city.training.dataset import pack_materials_to_numpy
from dens_city.utils.benchmark_dataset import find_repo_root, get_benchmark_dataset, resolve_external_roots
from dens_city.utils.solvents import get_solvent_descriptors_vector, normalize_solvent_name

logger = logging.getLogger(__name__)
PHYSICAL_DESCRIPTOR_WEIGHT: float = 2.0
SOLVENT_DESCRIPTOR_WEIGHT: float = 2.5

Z_FEATURE_DIM, D_REAL_DIM, D_PADDED_DIM, S_REAL_DIM, S_PADDED_DIM, KRR_PAD_TAIL_DIM, KRR_TOTAL_PADDED_DIM = (
    384,
    6,
    8,
    7,
    8,
    112,
    512,
)
D_PAD_DIM, S_PAD_DIM = D_PADDED_DIM - D_REAL_DIM, S_PADDED_DIM - S_REAL_DIM
D_IDX_HEAVY, D_IDX_OXYGEN, D_IDX_NITROGEN, D_IDX_HALOGEN, D_IDX_BORN, D_IDX_VDW = 0, 1, 2, 3, 4, 5

_KRR_WEIGHTS_CACHE: Dict[str, Dict[str, np.ndarray]] = {}
_KRR_DEVICE_CACHE: Dict[str, Dict[str, Any]] = {}


@dataclass
class StandardizedKRRFeatures:
    z_comb: np.ndarray
    z_mean: np.ndarray
    z_std: np.ndarray
    d_mean: np.ndarray
    d_std: np.ndarray
    s_mean: Optional[np.ndarray] = None
    s_std: Optional[np.ndarray] = None


@dataclass
class KRRFitResult:
    alpha: np.ndarray
    z_train: np.ndarray
    diag_a_inv: np.ndarray
    z_mean: np.ndarray
    z_std: np.ndarray
    d_mean: np.ndarray
    d_std: np.ndarray
    s_mean: Optional[np.ndarray]
    s_std: Optional[np.ndarray]
    sigma: float
    reg_lambda: float
    names: List[str]
    y_loo_pred: np.ndarray
    mae_loo: float
    rmse_loo: float


def extract_atom_counts(z_np: np.ndarray, mask_np: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute [n_heavy, n_O, n_N, n_halogen] counts from atomic numbers (1D or 2D)."""
    z_arr = np.asarray(z_np)
    z_2d = z_arr.reshape(1, -1) if z_arr.ndim == 1 else z_arr
    m_2d = np.ones_like(z_2d, dtype=np.float32) if mask_np is None else np.asarray(mask_np).reshape(z_2d.shape)
    out = np.stack(
        [np.sum(c * m_2d, axis=1) for c in (z_2d > 1, z_2d == 8, z_2d == 7, np.isin(z_2d, (9, 17, 35, 53)))], axis=1
    ).astype(np.float32)
    return out[0] if z_arr.ndim == 1 else out


def assemble_physical_descriptor_tensor(
    batch_atom_counts: np.ndarray | Sequence[Tuple[float, float, float, float]],
    gb_mean_tensor: Tensor,
    batch_vdw_solv: np.ndarray | Tensor | Sequence[float],
    batch_size: int,
) -> Tensor:
    """Construct the standardized (B, 8) physical descriptor device tensor."""
    vdw_t = (
        batch_vdw_solv.reshape(batch_size, 1)
        if isinstance(batch_vdw_solv, Tensor)
        else Tensor(np.asarray(batch_vdw_solv, dtype=np.float32), dtype=dtypes.float32).reshape(batch_size, 1)
    )
    return Tensor.cat(
        Tensor(np.asarray(batch_atom_counts, dtype=np.float32), dtype=dtypes.float32),
        gb_mean_tensor.reshape(batch_size, 1),
        vdw_t,
        Tensor.zeros(batch_size, D_PAD_DIM, dtype=dtypes.float32),
        dim=1,
    )


def standardize_krr_features(
    z_emb: np.ndarray, d_phys: np.ndarray, s_solv: Optional[np.ndarray] = None
) -> StandardizedKRRFeatures:
    """Z-score and apply authoritative descriptor weights to (Z, D_phys, [S_solv])."""
    z_mean, z_std = np.mean(z_emb, axis=0, keepdims=True), np.std(z_emb, axis=0, keepdims=True) + 1e-6
    d_mean, d_std = np.mean(d_phys, axis=0, keepdims=True), np.std(d_phys, axis=0, keepdims=True) + 1e-6
    blocks = [(z_emb - z_mean) / z_std, ((d_phys - d_mean) / d_std) * PHYSICAL_DESCRIPTOR_WEIGHT]
    s_mean = s_std = None
    if s_solv is not None:
        s_arr = np.asarray(s_solv, dtype=np.float32)
        s_mean, s_std = np.mean(s_arr, axis=0, keepdims=True), np.std(s_arr, axis=0, keepdims=True) + 1e-6
        blocks.append(((s_arr - s_mean) / s_std) * SOLVENT_DESCRIPTOR_WEIGHT)
    return StandardizedKRRFeatures(
        np.concatenate(blocks, axis=1).astype(np.float64), z_mean, z_std, d_mean, d_std, s_mean, s_std
    )


def _pairwise_sq_dists(x: np.ndarray) -> np.ndarray:
    x_sq = np.sum(x**2, axis=1, keepdims=True)
    return np.maximum(x_sq + x_sq.T - 2.0 * np.dot(x, x.T), 0.0)


def cluster_feature_duplicates(
    z_comb: np.ndarray,
    y_res: np.ndarray,
    y_calc: np.ndarray,
    y_expt: np.ndarray,
    names: List[str],
    datasets: List[str],
    tol_sq: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """Merge feature-space near-duplicates (e.g. isotopes/stereoisomers) to keep Gram matrix SPD."""
    d2, n_raw, visited, clusters = _pairwise_sq_dists(z_comb), len(z_comb), set(), []
    for i in range(n_raw):
        if i in visited:
            continue
        cl = [i] + [j for j in range(i + 1, n_raw) if j not in visited and d2[i, j] < tol_sq]
        visited.update(cl)
        clusters.append(cl)
    if len(clusters) == n_raw:
        return z_comb, y_res, y_calc, y_expt, names, datasets
    return (
        np.array([np.mean(z_comb[cl], axis=0) for cl in clusters], dtype=np.float64),
        np.array([float(np.mean(y_res[cl])) for cl in clusters], dtype=np.float32),
        np.array([float(np.mean(y_calc[cl])) for cl in clusters], dtype=np.float32),
        np.array([float(np.mean(y_expt[cl])) for cl in clusters], dtype=np.float32),
        [names[cl[0]] for cl in clusters],
        [datasets[cl[0]] for cl in clusters],
    )


def solve_krr_cholesky(
    z_comb: np.ndarray,
    y_res: np.ndarray,
    y_base: np.ndarray,
    y_expt: np.ndarray,
    sigma: float,
    reg_lambda: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Solve (K + lambda I) alpha = y_res in float64 and extract Sherman-Morrison LOOCV."""
    import scipy.linalg

    n = len(z_comb)
    A = np.exp(-_pairwise_sq_dists(z_comb.astype(np.float64)) / (2.0 * (sigma**2))) + reg_lambda * np.eye(
        n, dtype=np.float64
    )
    c_and_lower = scipy.linalg.cho_factor(A, lower=True, check_finite=False)
    alpha = scipy.linalg.cho_solve(c_and_lower, y_res.astype(np.float64), check_finite=False).astype(np.float32)
    V = scipy.linalg.solve_triangular(c_and_lower[0], np.eye(n, dtype=np.float64), lower=True, check_finite=False)
    diag_a_inv = np.sum(V**2, axis=0)
    y_loo_pred = (y_base + y_res.astype(np.float64) - (alpha.astype(np.float64) / diag_a_inv)).astype(np.float32)
    err = np.abs(y_loo_pred - y_expt)
    return alpha, diag_a_inv.astype(np.float32), y_loo_pred, float(np.mean(err)), float(np.sqrt(np.mean(err**2)))


def _solve_to_result(
    std: StandardizedKRRFeatures,
    z_comb: np.ndarray,
    y_res: np.ndarray,
    y_base: np.ndarray,
    y_expt: np.ndarray,
    sigma: float,
    reg_lambda: float,
    names: List[str],
) -> KRRFitResult:
    alpha, diag_a_inv, y_loo, mae, rmse = solve_krr_cholesky(z_comb, y_res, y_base, y_expt, sigma, reg_lambda)
    return KRRFitResult(
        alpha=alpha,
        z_train=z_comb.astype(np.float32),
        diag_a_inv=diag_a_inv,
        z_mean=std.z_mean.astype(np.float32),
        z_std=std.z_std.astype(np.float32),
        d_mean=std.d_mean.astype(np.float32),
        d_std=std.d_std.astype(np.float32),
        s_mean=std.s_mean.astype(np.float32) if std.s_mean is not None else None,
        s_std=std.s_std.astype(np.float32) if std.s_std is not None else None,
        sigma=float(sigma),
        reg_lambda=float(reg_lambda),
        names=names,
        y_loo_pred=y_loo,
        mae_loo=mae,
        rmse_loo=rmse,
    )


def fit_krr_model(
    z_emb: np.ndarray,
    d_phys: np.ndarray,
    y_base: np.ndarray,
    y_expt: np.ndarray,
    names: List[str],
    sigma: float = 10.0,
    reg_lambda: float = 0.1,
    s_solv: Optional[np.ndarray] = None,
) -> KRRFitResult:
    """Compose feature standardization and Cholesky KRR solve into a complete KRRFitResult."""
    std = standardize_krr_features(z_emb, d_phys, s_solv=s_solv)
    return _solve_to_result(std, std.z_comb, y_expt - y_base, y_base, y_expt, sigma, reg_lambda, names)


def save_krr_checkpoint(result: KRRFitResult, save_path: Union[str, Path]) -> Path:
    """Atomically save a fitted KRR model checkpoint and clear stale caches."""
    (p_out := Path(save_path)).parent.mkdir(parents=True, exist_ok=True)
    save_dict: Dict[str, Any] = {
        k: getattr(result, k).astype(np.float32)
        for k in ("alpha", "z_train", "diag_a_inv", "z_mean", "z_std", "d_mean", "d_std")
    }
    save_dict.update(
        {"sigma": float(result.sigma), "reg_lambda": float(result.reg_lambda), "names": np.array(result.names)}
    )
    if result.s_mean is not None and result.s_std is not None:
        save_dict["s_mean"], save_dict["s_std"] = result.s_mean.astype(np.float32), result.s_std.astype(np.float32)
    atomic_save_npz(p_out, save_dict, compressed=True)
    clear_krr_cache()
    return p_out


def clear_krr_cache() -> None:
    """Clear both host and device KRR weights caches."""
    _KRR_WEIGHTS_CACHE.clear()
    _KRR_DEVICE_CACHE.clear()


def _resolve_krr_path(weights: Union[str, Path]) -> Optional[Path]:
    from dens_city.boltzmann.hydration import checkpoint_candidates, ensure_egnn_checkpoint_and_data

    roots = resolve_external_roots(find_repo_root())
    cands = list(
        dict.fromkeys(
            [Path(weights), *(r / weights for r in roots), *checkpoint_candidates(filename=Path(weights).name)]
        )
    )
    p = next((c for c in cands if c.exists()), None)
    if p is None:
        try:
            ensure_egnn_checkpoint_and_data()
            p = next((c for c in cands if c.exists()), None)
        except Exception as exc:
            logger.warning("KRR checkpoint hydration failed for %s: %s", weights, exc)
    return p.resolve() if p is not None and p.exists() else None


def load_krr_weights(
    weights: Union[str, Path, Dict[str, np.ndarray]] = "data/checkpoints/krr_residual_weights.npz",
) -> Optional[Dict[str, np.ndarray]]:
    """Load and cache fitted Delta-KRR residual parameters on host CPU keyed by resolved path."""
    if isinstance(weights, dict):
        return weights
    if (resolved := _resolve_krr_path(weights)) is None:
        return None
    if (key := str(resolved)) in _KRR_WEIGHTS_CACHE:
        return dict(_KRR_WEIGHTS_CACHE[key])
    _KRR_WEIGHTS_CACHE[key] = data = dict(np.load(resolved, allow_pickle=False))
    return dict(data)


def _build_device_tensors(w_dict: Dict[str, np.ndarray]) -> Dict[str, Any]:
    z_raw = np.asarray(w_dict["z_train"], dtype=np.float32)
    alpha_raw = np.asarray(w_dict["alpha"], dtype=np.float32).reshape(-1, 1)
    n_real, orig_feat = z_raw.shape
    has_solvent = orig_feat >= (Z_FEATURE_DIM + D_REAL_DIM + S_REAL_DIM)
    n_pad = ((n_real + 127) // 128) * 128

    z_pad = np.zeros((n_pad, KRR_TOTAL_PADDED_DIM), dtype=np.float32)
    z_pad[:n_real, : Z_FEATURE_DIM + D_REAL_DIM] = z_raw[:, : Z_FEATURE_DIM + D_REAL_DIM]
    if has_solvent:
        z_pad[:n_real, Z_FEATURE_DIM + D_PADDED_DIM : Z_FEATURE_DIM + D_PADDED_DIM + S_REAL_DIM] = z_raw[
            :, Z_FEATURE_DIM + D_REAL_DIM : Z_FEATURE_DIM + D_REAL_DIM + S_REAL_DIM
        ]

    def _pad_t(arr: np.ndarray) -> Tensor:
        buf = np.zeros((n_pad, arr.shape[1]), dtype=np.float32)
        buf[:n_real, :] = arr
        return Tensor(buf, dtype=dtypes.float32)

    reg_lambda = float(w_dict["reg_lambda"]) if "reg_lambda" in w_dict else 0.0
    diag_t = loocv_t = None
    if "diag_a_inv" in w_dict:
        diag_f64 = np.asarray(w_dict["diag_a_inv"], dtype=np.float64).reshape(-1, 1)
        loocv_f64 = np.asarray(w_dict["alpha"], dtype=np.float64).reshape(-1, 1) * (
            (1.0 / np.maximum(diag_f64, 1e-12)) - reg_lambda
        )
        diag_t, loocv_t = _pad_t(diag_f64.astype(np.float32)), _pad_t(loocv_f64.astype(np.float32))

    def _t(key: str, fallback: Any = None) -> Tensor:
        return Tensor(
            np.asarray(w_dict[key], dtype=np.float32).reshape(1, -1) if key in w_dict else fallback,
            dtype=dtypes.float32,
        )

    dev = {
        "z_train": Tensor(z_pad, dtype=dtypes.float32),
        "z_train_sq": Tensor(np.sum(z_pad**2, axis=1, keepdims=True).T.astype(np.float32), dtype=dtypes.float32),
        "alpha": _pad_t(alpha_raw),
        "diag_a_inv": diag_t,
        "loocv_term": loocv_t,
        "density_mask": Tensor((np.arange(n_pad)[None, :] < n_real).astype(np.float32), dtype=dtypes.float32),
        "z_mean": _t("z_mean"),
        "z_std": _t("z_std"),
        "d_mean": _t("d_mean"),
        "d_std": _t("d_std"),
        "s_mean": _t("s_mean", np.zeros((1, S_REAL_DIM), dtype=np.float32)),
        "s_std": _t("s_std", np.ones((1, S_REAL_DIM), dtype=np.float32)),
    }
    Tensor.realize(*[v for v in dev.values() if isinstance(v, Tensor)])
    dev.update(
        {
            "sigma": float(w_dict["sigma"]),
            "reg_lambda": reg_lambda,
            "has_solvent_features": has_solvent,
            "n_train_real": n_real,
            "n_features": KRR_TOTAL_PADDED_DIM,
        }
    )
    return dev


def load_krr_device_tensors(
    weights: Union[str, Path, Dict[str, np.ndarray]] = "data/checkpoints/krr_residual_weights.npz",
) -> Optional[Dict[str, Any]]:
    """Load persistent 512D SIMD-aligned GPU device buffers for RBF kernel inference."""
    if isinstance(weights, dict):
        return _build_device_tensors(weights)
    if (resolved := _resolve_krr_path(weights)) is None:
        return None
    if (key := str(resolved)) in _KRR_DEVICE_CACHE:
        return dict(_KRR_DEVICE_CACHE[key])
    if (w_dict := load_krr_weights(resolved)) is None:
        return None
    _KRR_DEVICE_CACHE[key] = dev = _build_device_tensors(w_dict)
    return dict(dev)


def _normalize_solvent_tensor(s_solv: Optional[Union[str, np.ndarray, Tensor]], b_sz: int) -> Tensor:
    if isinstance(s_solv, Tensor):
        s_t = s_solv if len(s_solv.shape) == 2 else s_solv.reshape(1, -1)
        return s_t.repeat((b_sz, 1)) if s_t.shape[0] == 1 and b_sz > 1 else s_t
    if isinstance(s_solv, np.ndarray):
        s_arr = s_solv if len(s_solv.shape) == 2 else s_solv.reshape(1, -1)
        return Tensor((np.tile(s_arr, (b_sz, 1)) if s_arr.shape[0] == 1 and b_sz > 1 else s_arr).astype(np.float32))
    return Tensor(
        np.tile(get_solvent_descriptors_vector(s_solv if isinstance(s_solv, str) else "water"), (b_sz, 1)).astype(
            np.float32
        )
    )


def predict_krr_residual_tensor(
    z_mol: Tensor,
    d_phys: Tensor,
    s_solv: Optional[Union[str, np.ndarray, Tensor]] = None,
    weights: Union[str, Path, Dict[str, np.ndarray]] = "data/checkpoints/krr_residual_weights.npz",
    eval_loocv: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Pure tinygrad GPU kernel predicting Delta-KRR residual and epistemic similarity density."""
    if (dev := load_krr_device_tensors(weights)) is None:
        b_sz = z_mol.shape[0] if len(z_mol.shape) > 1 else 1
        return Tensor.zeros(b_sz, 1, dtype=dtypes.float32).realize(), Tensor.zeros(
            b_sz, 1, dtype=dtypes.float32
        ).realize()

    z_q = z_mol if len(z_mol.shape) == 2 else z_mol.reshape(1, -1)
    d_q = d_phys if len(d_phys.shape) == 2 else d_phys.reshape(1, -1)
    b_sz = z_q.shape[0]
    s_t = _normalize_solvent_tensor(s_solv, b_sz)
    s_block = (
        ((s_t[:, :S_REAL_DIM] - dev["s_mean"]) / dev["s_std"]) * SOLVENT_DESCRIPTOR_WEIGHT
        if dev.get("has_solvent_features", True)
        else Tensor.zeros(b_sz, S_REAL_DIM, dtype=dtypes.float32)
    )
    z_comb = Tensor.cat(
        (z_q - dev["z_mean"]) / dev["z_std"],
        ((d_q[:, :D_REAL_DIM] - dev["d_mean"]) / dev["d_std"]) * PHYSICAL_DESCRIPTOR_WEIGHT,
        Tensor.zeros(b_sz, D_PAD_DIM, dtype=dtypes.float32),
        s_block,
        Tensor.zeros(b_sz, S_PAD_DIM + KRR_PAD_TAIL_DIM, dtype=dtypes.float32),
        dim=1,
    )
    b_pad = 1 if b_sz == 1 else (1 << (b_sz - 1).bit_length())
    if b_pad > b_sz:
        z_comb = Tensor.cat(z_comb, Tensor.zeros(b_pad - b_sz, KRR_TOTAL_PADDED_DIM, dtype=dtypes.float32), dim=0)

    # Materialize RBF boundary (.contiguous()) so GEMMs vectorize cleanly instead of nested scalar reduction.
    d2 = (
        (
            (z_comb * z_comb).sum(axis=1, keepdim=True)
            + dev["z_train_sq"]
            - 2.0 * z_comb.matmul(dev["z_train"].transpose())
        )
        .maximum(0.0)
        .contiguous()
    )
    k_mat = (-d2 / (2.0 * (dev["sigma"] ** 2))).exp().contiguous()
    pred = k_mat.matmul(dev["alpha"])
    if eval_loocv and dev.get("diag_a_inv") is not None:
        match_mask = (d2 < 1e-4).cast(dtypes.float32) * dev["density_mask"]
        pred = pred - match_mask.matmul(dev["loocv_term"]) / match_mask.sum(axis=1, keepdim=True).maximum(1.0)
    density = (k_mat * dev["density_mask"]).sum(axis=1, keepdim=True)
    return (pred[:b_sz], density[:b_sz]) if b_pad > b_sz else (pred, density)


def predict_krr_residual(
    z_mol: Union[np.ndarray, Tensor],
    d_phys: Union[np.ndarray, Tensor],
    weights: Union[str, Path, Dict[str, np.ndarray]] = "data/checkpoints/krr_residual_weights.npz",
    s_solv: Optional[Union[str, np.ndarray, Tensor]] = None,
) -> Union[float, np.ndarray]:
    """Evaluate the trained Delta-KRR residual model returning float or NumPy array."""
    is_single = isinstance(z_mol, (Tensor, np.ndarray)) and len(z_mol.shape) == 1
    z_t, d_t = (x if isinstance(x, Tensor) else Tensor(np.asarray(x, dtype=np.float32)) for x in (z_mol, d_phys))
    pred_t, _ = predict_krr_residual_tensor(z_t, d_t, s_solv=s_solv, weights=weights)
    Tensor.realize(pred_t)
    arr = pred_t.numpy()
    return float(arr[0, 0]) if is_single else arr.reshape(-1)


def _load_evaluated_pairs(
    eval_solvatum_log: str, eval_freesolv_log: str, sv_ds: Any, fs_ds: Any
) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    sv_map = {
        (str(e.solute_id).strip(), normalize_solvent_name(e.solvent_name).upper()): e for e in sv_ds.load_entries()
    }
    if (log_solv := Path(eval_solvatum_log)).exists():
        for r in (json.loads(line) for line in log_solv.read_text(encoding="utf-8").splitlines() if line.strip()):
            sid, sname = (
                str(r.get("solute_id") or "").strip(),
                normalize_solvent_name(str(r.get("solvent_name") or "")).upper(),
            )
            if (e := sv_map.get((sid, sname))) is not None:
                pairs.append(
                    {
                        "solute_key": sid,
                        "smiles": e.smiles,
                        "solvent_name": sname,
                        "calc": float(r["solvation_free_energy_kcal_mol"]),
                        "born": float(r.get("born_solvation_kcal_mol") or 0.0),
                        "expt": float(e.expt_dG_solv),
                        "dataset": "solvatum",
                    }
                )
    fs_entries = fs_ds.load_entries()
    name_to_fs, iupac_to_fs = (
        {e.properties.get("mobley_id", e.solute_id): e for e in fs_entries},
        {e.solute_name.lower().replace(" ", "_"): e for e in fs_entries},
    )
    if (log_fs := Path(eval_freesolv_log)).exists():
        for r in (json.loads(line) for line in log_fs.read_text(encoding="utf-8").splitlines() if line.strip()):
            if (
                e := name_to_fs.get(m_name := Path(r["material_name"]).stem.lower()) or iupac_to_fs.get(m_name)
            ) is not None and e.smiles:
                pairs.append(
                    {
                        "solute_key": e.solute_id,
                        "smiles": e.smiles,
                        "solvent_name": "WATER",
                        "calc": float(r["solvation_free_energy_kcal_mol"]),
                        "born": float(r.get("born_solvation_kcal_mol") or 0.0),
                        "expt": float(e.expt_dG_solv),
                        "dataset": "freesolv",
                    }
                )
    return pairs


def _deduplicate_by_canonical_smiles(pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from rdkit import Chem

    dedup: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for p in pairs:
        m = Chem.MolFromSmiles(p["smiles"])
        dedup.setdefault(
            (Chem.MolToSmiles(m, isomericSmiles=False) if m else p["smiles"], p["solvent_name"]), []
        ).append(p)
    return [
        {**plist[0], **{k: float(np.mean([x[k] for x in plist])) for k in ("expt", "calc", "born")}}
        for plist in dedup.values()
    ]


def _extract_solute_embeddings(
    pairs: List[Dict[str, Any]],
    ds_by_name: Dict[str, Any],
    egnn: Any,
    n_sites: int = 128,
    batch_size: int = 32,
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray], Dict[str, List[float]]]:
    key_to_ds = {p["solute_key"]: p["dataset"] for p in pairs}
    solute_mats = {k: ds_by_name[ds].get_material(k) for k, ds in key_to_ds.items()}
    valid_pairs = [p for p in pairs if solute_mats.get(p["solute_key"]) is not None]
    unique_keys, solute_gf, solute_phys = sorted({p["solute_key"] for p in valid_pairs}), {}, {}
    if not unique_keys:
        return valid_pairs, solute_gf, solute_phys

    c_buf, z_buf = (
        Tensor.zeros(batch_size, n_sites, 3, dtype=dtypes.float32),
        Tensor.zeros(batch_size, n_sites, dtype=dtypes.float32),
    )
    m_buf, mol_buf = (
        Tensor.zeros(batch_size, n_sites, 1, dtype=dtypes.float32),
        Tensor.zeros(batch_size, dtype=dtypes.float32),
    )
    bq_buf, gf_buf = (
        Tensor.zeros(batch_size, n_sites, dtype=dtypes.float32),
        Tensor.zeros(batch_size, 3 * egnn.hidden_dim, dtype=dtypes.float32),
    )
    Tensor.realize(c_buf, z_buf, m_buf, mol_buf, bq_buf, gf_buf)

    @TinyJit
    @Context(TRAINING=0)
    def _embed_chunk(c: Tensor, z: Tensor, m: Tensor, mol_m: Tensor, bq: Tensor) -> None:
        _, _, _, _, gf = egnn.compute_solvation_readouts(
            x=c,
            atomic_numbers=z,
            atom_mask=m,
            molecule_mask=mol_m,
            total_charge=0.0,
            base_charges=bq,
            detach_trunk=True,
            return_global=True,
        )
        Tensor.realize(gf_buf.assign(gf))

    for idx in range(0, len(unique_keys), batch_size):
        chunk_keys = unique_keys[idx : idx + batch_size]
        mats_chunk = [solute_mats[k] for k in chunk_keys]
        n_real = len(mats_chunk)
        c_np, z_np, m_np, bq_np, _ = pack_materials_to_numpy(mats_chunk, batch_size, n_sites)
        mol_m = np.array([1.0] * n_real + [0.0] * (batch_size - n_real), dtype=np.float32)
        Tensor.realize(
            c_buf.assign(Tensor(c_np)),
            z_buf.assign(Tensor(z_np)),
            m_buf.assign(Tensor(m_np)),
            mol_buf.assign(Tensor(mol_m)),
            bq_buf.assign(Tensor(bq_np)),
        )
        _embed_chunk(c_buf, z_buf, m_buf, mol_buf, bq_buf)
        gf_arr, counts = gf_buf.numpy()[:n_real], extract_atom_counts(z_np[:n_real], m_np[:n_real].squeeze(-1))
        for i, k in enumerate(chunk_keys):
            solute_gf[k], solute_phys[k] = gf_arr[i], counts[i].tolist()
    return valid_pairs, solute_gf, solute_phys


def recalibrate_universal_krr(
    sigma: float = 25.0,
    reg_lambda: float = 1e-3,
    save_path: str = "data/checkpoints/krr_residual_weights.npz",
    eval_solvatum_log: str = "runs/test_solvatum_bs128_eval/pipeline_summary.jsonl",
    eval_freesolv_log: str = "runs/test_freesolv_bs128_verify/pipeline_summary.jsonl",
    deduplicate: bool = True,
    verbose: bool = True,
    egnn: Optional[Any] = None,
) -> Tuple[float, float, float]:
    """Universal Delta-KRR recalibration composing log loading, deduplication, embedding, and Cholesky solve."""
    sv_ds, fs_ds = get_benchmark_dataset("solvatum"), get_benchmark_dataset("freesolv")
    pairs = _load_evaluated_pairs(eval_solvatum_log, eval_freesolv_log, sv_ds, fs_ds)
    if not pairs:
        raise RuntimeError("No evaluated candidate pairs loaded for KRR recalibration!")
    if deduplicate:
        pairs = _deduplicate_by_canonical_smiles(pairs)

    if egnn is None:
        from dens_city.utils.pipeline import get_global_egnn_model

        egnn = get_global_egnn_model()
    valid_pairs, solute_gf, solute_phys = _extract_solute_embeddings(
        pairs, {"solvatum": sv_ds, "freesolv": fs_ds}, egnn
    )
    solv_cache: Dict[str, np.ndarray] = {}
    Z = np.array([solute_gf[p["solute_key"]] for p in valid_pairs], dtype=np.float32)
    D = np.array(
        [solute_phys[p["solute_key"]] + [p["born"], p["calc"] - p["born"]] for p in valid_pairs], dtype=np.float32
    )
    S = np.array(
        [
            solv_cache.setdefault(p["solvent_name"], get_solvent_descriptors_vector(p["solvent_name"]))
            for p in valid_pairs
        ],
        dtype=np.float32,
    )
    y_calc, y_expt = (
        np.array([p["calc"] for p in valid_pairs], dtype=np.float32),
        np.array([p["expt"] for p in valid_pairs], dtype=np.float32),
    )
    names, datasets = (
        [f"{p['solute_key']}::{p['solvent_name']}" for p in valid_pairs],
        [p["dataset"] for p in valid_pairs],
    )
    std = standardize_krr_features(Z, D, s_solv=S)
    z_comb, y_res, y_calc, y_expt, names, datasets = cluster_feature_duplicates(
        std.z_comb, y_expt - y_calc, y_calc, y_expt, names, datasets
    )
    res = _solve_to_result(std, z_comb, y_res, y_calc, y_expt, sigma, reg_lambda, names)
    is_fs, loo_err = np.array([ds == "freesolv" for ds in datasets]), np.abs(res.y_loo_pred - y_expt)
    mae_fs, mae_sv = (
        (float(np.mean(loo_err[is_fs])) if np.any(is_fs) else 0.0),
        (float(np.mean(loo_err[~is_fs])) if np.any(~is_fs) else 0.0),
    )
    save_krr_checkpoint(res, save_path)
    if verbose:
        print(
            f"[KRR-RECALIBRATE] N={len(z_comb)} | Overall LOOCV MAE={res.mae_loo:.4f} | Solvatum={mae_sv:.4f} | FreeSolv={mae_fs:.4f}"
        )
    return res.mae_loo, mae_sv, mae_fs
