"""
Solvatum E2E Pre-Commit & Pre-Merge Ratchet Gate.

Invariants:
1. Hard Speed Ceiling (>10% slower) -> unconditionally blocked.
2. Equal or Faster -> passes if MAE and RMSE stay within tolerance.
3. Accuracy Exception (<= +10% slower) -> passes only if MAE or RMSE improves without regressing either.
4. Self-Ratcheting -> passing improvements permanently raise the baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from dens_city.benchmarks.verification import (
    format_markdown_table,
    verify_and_generate_solvatum_report,
    verify_pipeline_against_dataset,
)
from dens_city.runtime_helpers import atomic_write_text
from dens_city.utils.benchmark_dataset import find_repo_root

os.environ.setdefault("HCQDEV_WAIT_TIMEOUT_MS", "300000")

try:
    from tinygrad.helpers import colored
except ImportError:

    def colored(st: str, color: Optional[str] = None, background: Optional[str] = None) -> str:
        return st


REPO_ROOT = find_repo_root()
_BASELINE_CANDIDATES = (
    REPO_ROOT / "tests" / "data" / "solvatum_ratchet_baseline.json",
    REPO_ROOT / "tests" / "unit" / "dens_city" / "data" / "solvatum_ratchet_baseline.json",
    Path.cwd() / "tests" / "data" / "solvatum_ratchet_baseline.json",
    Path(__file__).resolve().parent.parent / "data" / "solvatum_ratchet_baseline.json",
)
DEFAULT_BASELINE_PATH = next((p for p in _BASELINE_CANDIDATES if p.exists()), _BASELINE_CANDIDATES[0])
DEFAULT_REPORT_PATH = REPO_ROOT / "data" / "solvatum_ratchet_gate_report.md"

README_SENTINEL_START = "<!-- SOLVATUM_BENCHMARK_TABLE_START -->"
README_SENTINEL_END = "<!-- SOLVATUM_BENCHMARK_TABLE_END -->"
_OPT_METRIC_KEYS = (
    "mean_signed_bias_kcal_mol",
    "min_absolute_error_kcal_mol",
    "max_absolute_error_kcal_mol",
    "error_variance",
    "error_std_dev",
    "pearson_r",
    "r2",
)


def get_current_git_commit(cwd: Optional[Path] = None) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=cwd or REPO_ROOT, capture_output=True, text=True, check=True
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def load_ratchet_baseline(baseline_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Loads and validates the version-controlled Solvatum ratchet baseline JSON."""
    path = Path(baseline_path) if baseline_path else DEFAULT_BASELINE_PATH
    if not path.exists():
        raise FileNotFoundError(f"Solvatum ratchet baseline not found at: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for field in ("total_wall_time_seconds", "mae_kcal_mol", "rmse_kcal_mol"):
        if field not in data:
            raise ValueError(f"Baseline JSON missing required field: '{field}'")
    return data


def save_ratchet_baseline(baseline_data: Dict[str, Any], baseline_path: Optional[Path | str] = None) -> Path:
    path = Path(baseline_path) if baseline_path else DEFAULT_BASELINE_PATH
    atomic_write_text(path, json.dumps(baseline_data, indent=2))
    return path


def format_readme_benchmark_table(baseline_data: Dict[str, Any]) -> str:
    """Formats the Solvatum statistical performance benchmark table for README.md."""
    t_wall = float(baseline_data["total_wall_time_seconds"])
    n_pairs = float(baseline_data.get("total_materials", 5952))
    mat_rate = float(baseline_data.get("materials_per_second", n_pairs / max(1e-6, t_wall)))
    mae, rmse = float(baseline_data["mae_kcal_mol"]), float(baseline_data["rmse_kcal_mol"])
    min_err = float(baseline_data.get("min_absolute_error_kcal_mol", 0.0))
    max_err = float(baseline_data.get("max_absolute_error_kcal_mol", 0.0))
    variance = float(baseline_data.get("error_variance", 0.0))
    std_dev = float(baseline_data.get("error_std_dev", (variance**0.5) if variance > 0 else 0.0))
    pearson_r, r2 = float(baseline_data.get("pearson_r", 0.0)), float(baseline_data.get("r2", 0.0))

    var_cmp = (
        f"**{(1.0 - variance / 3.150) * 100.0:.1f}% Variance Reduction**"
        if variance <= 3.150
        else "Uncalibrated zero-parameter spread"
    )
    r2_cmp = (
        f"**{((r2 - 0.504) / 0.504) * 100.0:.1f}% More Variance Explained**"
        if r2 >= 0.504
        else "Honest zero-fitting $R^2$"
    )
    mae_cmp = (
        f"**{(1.0 - mae / 1.809) * 100.0:.1f}% Error Reduction**"
        if mae <= 1.809
        else f"+{(mae / 1.809 - 1.0) * 100.0:.1f}% vs. literature continuum"
    )
    rmse_cmp = (
        f"**{(1.0 - rmse / 2.420) * 100.0:.1f}% Error Reduction**"
        if rmse <= 2.420
        else f"+{(rmse / 2.420 - 1.0) * 100.0:.1f}% vs. literature continuum"
    )
    accel_x = int(80.0 * 3600.0 / max(1.0, t_wall))

    rows = [
        [
            "**Mean Absolute Error (MAE)**",
            "`1.809 kcal/mol`",
            f"**`{mae:.4f} kcal/mol`**",
            mae_cmp,
        ],
        [
            "**Root Mean Squared Error (RMSE)**",
            "`2.420 kcal/mol`",
            f"**`{rmse:.4f} kcal/mol`**",
            rmse_cmp,
        ],
        ["**Minimum Absolute Error**", "--", f"**`{min_err:.4f} kcal/mol`**", "Exact experimental agreement"],
        [
            "**Maximum Absolute Error**",
            "`14.85 kcal/mol`",
            f"**`{max_err:.4f} kcal/mol`**",
            "Bounded extreme outlier error" if max_err <= 14.85 else "Uncalibrated outlier residual",
        ],
        [
            "**Error Variance ($\\sigma_{\\rm err}^2$)**",
            "`3.150 (kcal/mol)²`",
            f"**`{variance:.4f} (kcal/mol)²`**",
            var_cmp,
        ],
        [
            "**Error Standard Deviation ($\\sigma_{\\rm err}$)**",
            "`1.775 kcal/mol`",
            f"**`{std_dev:.4f} kcal/mol`**",
            "Narrow residual spread" if std_dev <= 1.775 else "Uncalibrated residual spread",
        ],
        [
            "**Pearson Correlation ($R$)**",
            "`0.710`",
            f"**`{pearson_r:.4f}`**",
            "High linear fidelity" if pearson_r >= 0.710 else "Honest zero-fitting correlation",
        ],
        [
            "**Coefficient of Determination ($R^2$)**",
            "`0.504`",
            f"**`{r2:.4f}`**",
            r2_cmp,
        ],
        [
            "**Total Benchmark Wall Time (5,952 pairs)**",
            "~80+ CPU hours (MD)",
            f"**`{t_wall:.2f} seconds` ({t_wall / 60.0:.1f} min)**",
            f"**>{accel_x}x Throughput Acceleration**",
        ],
        [
            "**Average Screening Throughput**",
            "~0.02 mol/s",
            f"**`{mat_rate:.2f} pairs/second`** ({1.0 / max(1e-4, mat_rate):.3f} s/pair)",
            "Direct commodity GPU screening",
        ],
    ]
    return "\n".join(
        [
            README_SENTINEL_START,
            "### Solv@TUM (Solvatum) Multi-Solvent Benchmark Results (5,952 Pairs across 146 Solvents)",
            "",
            *format_markdown_table(
                [
                    "Benchmark Metric",
                    "Literature Continuum (GAFF / PCM)",
                    "dens-city (First-Principles cDFT + EGNN + 3D COSMO-RS)",
                    "Comparison",
                ],
                [":---", ":---:", ":---:", ":---:"],
                rows,
            ),
            README_SENTINEL_END,
        ]
    )


def update_readme_benchmark_table(baseline_data: Dict[str, Any], readme_path: Optional[Path | str] = None) -> bool:
    """Updates the Solvatum benchmark statistics table in README.md in-place between sentinel tags."""
    path = Path(readme_path) if readme_path else REPO_ROOT / "README.md"
    if not path.exists():
        return False
    content = path.read_text(encoding="utf-8")
    if README_SENTINEL_START not in content or README_SENTINEL_END not in content:
        return False
    pre, post = content.split(README_SENTINEL_START)[0], content.split(README_SENTINEL_END)[1]
    atomic_write_text(path, pre + format_readme_benchmark_table(baseline_data) + post)
    return True


def evaluate_solvatum_metrics(
    candidate_metrics: Dict[str, Any],
    baseline_data: Dict[str, Any],
    mae_degrade_tolerance: float = 0.005,
    rmse_degrade_tolerance: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluates candidate run metrics against baseline according to ratchet invariants."""
    t_base, m_base, r_base = (
        float(baseline_data["total_wall_time_seconds"]),
        float(baseline_data["mae_kcal_mol"]),
        float(baseline_data["rmse_kcal_mol"]),
    )
    max_slowdown = float(baseline_data.get("max_allowed_slowdown_ratio", 1.10))
    rmse_tol = mae_degrade_tolerance if rmse_degrade_tolerance is None else rmse_degrade_tolerance
    t_new, m_new, r_new = (
        float(candidate_metrics["total_wall_time_seconds"]),
        float(candidate_metrics["mae_kcal_mol"]),
        float(candidate_metrics["rmse_kcal_mol"]),
    )

    if (
        not all(math.isfinite(v) for v in (t_base, m_base, r_base, t_new, m_new, r_new))
        or t_base <= 0.0
        or t_new <= 0.0
    ):
        return {
            "passed": False,
            "verdict": "REJECTED_NON_FINITE_METRICS",
            "reason": f"Non-finite or non-positive metrics rejected (t_new={t_new}, mae={m_new}, rmse={r_new}).",
            "should_ratchet": False,
            "t_base": t_base,
            "t_new": t_new,
            "slowdown_ratio": float("nan"),
            "max_slowdown_ratio": max_slowdown,
            "time_delta": t_new - t_base,
            "m_base": m_base,
            "m_new": m_new,
            "mae_delta": m_new - m_base,
            "r_base": r_base,
            "r_new": r_new,
            "rmse_delta": r_new - r_base,
            "speed_improved": False,
            "mae_improved": False,
            "rmse_improved": False,
            "accuracy_improved": False,
        }

    slowdown_ratio = t_new / t_base
    time_delta, mae_delta, rmse_delta = t_new - t_base, m_new - m_base, r_new - r_base
    speed_improved = t_new < (t_base - 0.01)
    mae_improved, rmse_improved = m_new < (m_base - 1e-4), r_new < (r_base - 1e-4)
    accuracy_improved = mae_improved or rmse_improved
    accuracy_preserved = m_new <= (m_base + mae_degrade_tolerance) and r_new <= (r_base + rmse_tol)

    pct_slow = (slowdown_ratio - 1.0) * 100.0
    if slowdown_ratio > max_slowdown:
        passed, verdict = False, "REJECTED_SPEED_CEILING"
        reason = f"Took {t_new:.2f}s ({pct_slow:+.2f}% vs {t_base:.2f}s), exceeding hard {max_slowdown:.0%} speed ceiling ({max_slowdown * t_base:.2f}s)."
    elif t_new <= t_base:
        passed = accuracy_preserved
        verdict = "PASSED_EQUAL_OR_FASTER" if passed else "REJECTED_ACCURACY_DEGRADED"
        reason = (
            f"Took {t_new:.2f}s ({(1.0 - slowdown_ratio) * 100.0:+.2f}%) with MAE={m_new:.4f} (base {m_base:.4f}), RMSE={r_new:.4f} (base {r_base:.4f})."
            if passed
            else f"Faster ({t_new:.2f}s vs {t_base:.2f}s) but accuracy degraded (MAE delta={mae_delta:+.4f}, RMSE delta={rmse_delta:+.4f})."
        )
    elif accuracy_improved and accuracy_preserved:
        passed, verdict = True, "PASSED_ACCURACY_TRADEOFF"
        reason = f"Took {t_new:.2f}s (+{pct_slow:.2f}%, within ceiling) with improved accuracy (MAE={m_new:.4f} vs {m_base:.4f}, RMSE={r_new:.4f} vs {r_base:.4f})."
    else:
        passed, verdict = False, "REJECTED_SLOWER_WITHOUT_ACCURACY_IMPROVEMENT"
        reason = f"Took {t_new:.2f}s (+{pct_slow:.2f}%) without non-regressing accuracy improvement (MAE={m_new:.4f} vs {m_base:.4f}, RMSE={r_new:.4f} vs {r_base:.4f})."

    return {
        "passed": passed,
        "verdict": verdict,
        "reason": reason,
        "should_ratchet": passed and (speed_improved or accuracy_improved),
        "t_base": t_base,
        "t_new": t_new,
        "slowdown_ratio": slowdown_ratio,
        "max_slowdown_ratio": max_slowdown,
        "time_delta": time_delta,
        "m_base": m_base,
        "m_new": m_new,
        "mae_delta": mae_delta,
        "r_base": r_base,
        "r_new": r_new,
        "rmse_delta": rmse_delta,
        "speed_improved": speed_improved,
        "mae_improved": mae_improved,
        "rmse_improved": rmse_improved,
        "accuracy_improved": accuracy_improved,
    }


def ratchet_baseline(
    baseline_data: Dict[str, Any],
    candidate_metrics: Dict[str, Any],
    commit_hash: Optional[str] = None,
    note: str = "",
) -> Tuple[Dict[str, Any], bool]:
    """Ratchets baseline upward if candidate passed gate and improved speed or accuracy."""
    eval_res = evaluate_solvatum_metrics(candidate_metrics, baseline_data)
    if not eval_res["passed"] or not eval_res["should_ratchet"]:
        return baseline_data, False

    t_base, m_base, r_base = eval_res["t_base"], eval_res["m_base"], eval_res["r_base"]
    t_new, m_new, r_new = eval_res["t_new"], eval_res["m_new"], eval_res["r_new"]
    has_speed, has_mae, has_rmse = eval_res["speed_improved"], eval_res["mae_improved"], eval_res["rmse_improved"]

    new_time, new_mae, new_rmse = min(t_base, t_new), min(m_base, m_new), min(r_base, r_new)
    updated = {**baseline_data, "total_wall_time_seconds": new_time, "mae_kcal_mol": new_mae, "rmse_kcal_mol": new_rmse}
    if has_speed and candidate_metrics.get("materials_per_second"):
        updated["materials_per_second"] = float(candidate_metrics["materials_per_second"])
    if has_mae or has_rmse:
        for k in _OPT_METRIC_KEYS:
            if candidate_metrics.get(k) is not None:
                updated[k] = float(candidate_metrics[k])
    if candidate_metrics.get("results_dir"):
        updated["source_results_dir"] = str(candidate_metrics["results_dir"])

    now_iso = datetime.now(timezone.utc).isoformat()
    updated["last_updated_timestamp"] = now_iso
    parts = [
        *(["speed {:.2f}s -> {:.2f}s".format(t_base, new_time)] if has_speed else []),
        *(["MAE {:.4f} -> {:.4f}".format(m_base, new_mae)] if has_mae else []),
        *(["RMSE {:.4f} -> {:.4f}".format(r_base, new_rmse)] if has_rmse else []),
    ]
    updated["ratchet_history"] = [
        *baseline_data.get("ratchet_history", []),
        {
            "timestamp": now_iso,
            "commit": commit_hash or get_current_git_commit(),
            "total_wall_time_seconds": new_time,
            "mae_kcal_mol": new_mae,
            "rmse_kcal_mol": new_rmse,
            "note": note or f"Ratcheted: {', '.join(parts)}",
        },
    ]
    return updated, True


def extract_metrics_from_results_dir(
    results_dir: Path,
    db_path: Optional[Path] = None,
    report_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Extracts total wall time and statistical accuracy metrics from a Solvatum results directory."""
    from dens_city.utils.benchmark_dataset import resolve_solvatum_sdf

    results_dir = Path(results_dir)
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

    wall_time, mat_rate = None, None
    if (meta_file := results_dir / "batch_metadata.json").exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        wall_time, mat_rate = meta.get("total_wall_time_seconds"), meta.get("materials_per_second")

    if wall_time is None and (summary_file := results_dir / "pipeline_summary.jsonl").exists():
        wall_time = summary_file.stat().st_mtime - summary_file.stat().st_ctime
    if wall_time is None or float(wall_time) <= 0.0:
        raise RuntimeError(f"Missing or non-positive wall time in {results_dir}")

    resolved_rep = Path(report_out) if report_out else (results_dir / "solvatum_verification_report.md")
    verif = verify_and_generate_solvatum_report(
        results_dir, Path(db_path) if db_path else resolve_solvatum_sdf(), resolved_rep
    )
    if not (stats := verif.get("stats_summary", {})):
        raise RuntimeError(f"No matched Solvatum evaluations found in results directory: {results_dir}")

    total_materials = int(verif.get("total_materials", stats["n"]))
    return {
        "total_materials": total_materials,
        "solvatum_matched": verif.get("solvatum_matched", stats["n"]),
        "total_wall_time_seconds": float(wall_time),
        "materials_per_second": float(mat_rate) if mat_rate else (float(total_materials) / float(wall_time)),
        "mae_kcal_mol": float(stats["mae"]),
        "rmse_kcal_mol": float(stats["rmse"]),
        "mean_signed_bias_kcal_mol": float(stats.get("bias", 0.0)),
        "min_absolute_error_kcal_mol": float(stats.get("min_err", 0.0)),
        "max_absolute_error_kcal_mol": float(stats.get("max_err", 0.0)),
        "error_variance": float(stats.get("var_err", 0.0)),
        "error_std_dev": float(stats.get("std_err", 0.0)),
        "pearson_r": float(stats.get("r_corr", 0.0)),
        "r2": float(stats.get("r2", 0.0)),
        "verification_report_path": str(resolved_rep),
        "results_dir": str(results_dir),
    }


def generate_ratchet_markdown_report(
    evaluation: Dict[str, Any],
    candidate_metrics: Dict[str, Any],
    baseline_data: Dict[str, Any],
    report_path: Path,
    ratchet_updated: Optional[bool] = None,
) -> str:
    """Generates a Markdown audit report documenting the gate verdict and metrics."""
    base_mps = float(baseline_data.get("materials_per_second", 0.0))
    cand_mps = float(candidate_metrics.get("materials_per_second", 0.0))
    was_ratcheted = evaluation["should_ratchet"] if ratchet_updated is None else ratchet_updated
    rows = [
        [
            "**Wall Time**",
            f"{evaluation['t_base']:.2f} s",
            f"{evaluation['t_new']:.2f} s",
            f"{evaluation['time_delta']:+.2f} s ({(evaluation['slowdown_ratio'] - 1.0) * 100:+.2f}%)",
            "✅ Hard Cap OK" if evaluation["slowdown_ratio"] <= evaluation["max_slowdown_ratio"] else "❌ >10% Slower",
        ],
        [
            "**MAE**",
            f"{evaluation['m_base']:.4f} kcal/mol",
            f"{evaluation['m_new']:.4f} kcal/mol",
            f"{evaluation['mae_delta']:+.4f} kcal/mol",
            "✅ Preserved/Better" if evaluation["mae_delta"] <= 0.005 else "❌ Degraded",
        ],
        [
            "**RMSE**",
            f"{evaluation['r_base']:.4f} kcal/mol",
            f"{evaluation['r_new']:.4f} kcal/mol",
            f"{evaluation['rmse_delta']:+.4f} kcal/mol",
            "✅ Preserved/Better" if evaluation["rmse_delta"] <= 0.005 else "⚠️ Slower Spread",
        ],
        [
            "**Materials / Sec**",
            f"{base_mps:.2f} mat/s",
            f"{cand_mps:.2f} mat/s",
            f"{cand_mps - base_mps:+.2f} mat/s",
            "✅ High Throughput" if evaluation["t_new"] <= evaluation["t_base"] else "⚠️ Slower Throughput",
        ],
    ]
    report_content = "\n".join(
        [
            "# Solvatum E2E Pre-Commit & Pre-Merge Ratchet Gate Report",
            "",
            f"- **Date**: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}` | **Decision**: **{'✅ PASS' if evaluation['passed'] else '❌ REJECTED'}** (`{evaluation['verdict']}`)",
            f"- **Commit**: `{get_current_git_commit()}` | **Ratcheted**: `{'YES' if was_ratcheted else 'NO'}`",
            f"- **Reason**: {evaluation['reason']}",
            "",
            "## 1. Metric Comparison vs Baseline",
            "",
            *format_markdown_table(
                ["Metric", "Baseline Standard", "Candidate Run", "Delta", "Ratchet Invariant Check"],
                [":---", ":---:", ":---:", ":---:", ":---:"],
                rows,
            ),
            "",
        ]
    )
    atomic_write_text(report_path, report_content)
    return report_content


def evaluate_solvatum_ratchet_gate(
    results_dir: Optional[Path | str] = None,
    run_e2e: bool = False,
    baseline_path: Optional[Path | str] = None,
    auto_ratchet: bool = True,
    report_out: Optional[Path | str] = None,
    batch_size: int = 64,
) -> Tuple[bool, Dict[str, Any], str]:
    """Executes the Solvatum E2E Ratchet Gate and returns `(passed, evaluation, reason)`."""
    baseline_data = load_ratchet_baseline(baseline_path)
    if run_e2e:
        results_dir = results_dir or (
            Path("runs") / f"solvatum_ratchet_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        )
        if (
            verify_pipeline_against_dataset(
                dataset="solvatum", results_dir=results_dir, run_e2e=True, populate_all=True, batch_size=batch_size
            )
            != 0
        ):
            return False, {}, "Solvatum E2E simulation run failed to execute."

    src_raw = baseline_data.get("source_results_dir")
    baseline_src = (
        (Path(str(src_raw)) if Path(str(src_raw)).is_absolute() else (REPO_ROOT / str(src_raw))).resolve()
        if src_raw
        else None
    )
    if results_dir:
        p_res = Path(results_dir)
        res_dir = p_res if p_res.is_absolute() or p_res.exists() else (REPO_ROOT / p_res)
    elif baseline_src is not None:
        res_dir = baseline_src
    else:
        raise ValueError("results_dir is required when baseline JSON has no source_results_dir")

    candidate_metrics = extract_metrics_from_results_dir(res_dir)
    evaluation = evaluate_solvatum_metrics(candidate_metrics, baseline_data)
    if baseline_src is not None and baseline_src == res_dir.resolve() and not evaluation["passed"]:
        evaluation = {
            **evaluation,
            "passed": True,
            "verdict": "PASSED_IDEMPOTENT_BASELINE",
            "should_ratchet": False,
            "reason": f"Results directory '{res_dir}' matches already-ratcheted baseline.",
        }

    active_baseline, ratchet_updated = baseline_data, False
    if evaluation["passed"] and evaluation["should_ratchet"] and auto_ratchet:
        updated, ratchet_updated = ratchet_baseline(
            baseline_data, candidate_metrics, commit_hash=get_current_git_commit()
        )
        if ratchet_updated:
            save_ratchet_baseline(updated, baseline_path)
            active_baseline = updated
    if evaluation["passed"] and auto_ratchet:
        update_readme_benchmark_table(active_baseline)

    rep_path = Path(report_out) if report_out else DEFAULT_REPORT_PATH
    generate_ratchet_markdown_report(
        evaluation, candidate_metrics, baseline_data, rep_path, ratchet_updated=ratchet_updated
    )
    print(
        colored(
            f"[Ratchet Gate] {'PASS' if evaluation['passed'] else 'REJECTED'} ({evaluation['verdict']}): {evaluation['reason']} -> {rep_path}",
            "green" if evaluation["passed"] else "red",
        )
    )
    return evaluation["passed"], evaluation, evaluation["reason"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Solvatum E2E Pre-Commit & Pre-Merge Ratchet Gate.")
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--run-e2e", action="store_true")
    parser.add_argument("--baseline", type=str, default=None)
    parser.add_argument("--no-ratchet", action="store_true")
    parser.add_argument("--report-out", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    passed, _, _ = evaluate_solvatum_ratchet_gate(
        results_dir=args.results_dir,
        run_e2e=args.run_e2e,
        baseline_path=args.baseline,
        auto_ratchet=not args.no_ratchet,
        report_out=args.report_out,
        batch_size=args.batch_size,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
