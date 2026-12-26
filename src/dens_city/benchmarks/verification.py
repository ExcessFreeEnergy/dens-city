"""Offline Simulation Verification & Benchmark Validation Reporter."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dens_city.runtime_helpers import atomic_write_text
from dens_city.utils.benchmark_dataset import SolvationBenchmarkEntry, SolvationDataset

_PAIR_PREFIX_RE = re.compile(r"^(?:SOLVATUM|FREESOLV|[A-Z0-9]+)_([^_]+)_(.*)$")


def _normalize_key(value: str) -> str:
    return re.sub(r"[^\w]", "", value.upper())


def format_markdown_table(headers: Sequence[str], align: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    """Formats a GitHub-flavored Markdown table from headers, alignments, and rows."""
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
        *("| " + " | ".join(r) + " |" for r in rows),
    ]


def _format_pair_row(p: Dict[str, Any]) -> List[str]:
    return [
        f"`{p['solute_name']}`",
        f"`{p['solvent']}`",
        f"`{p['solvent_class']}`",
        f"{p['expt_dG']:+.2f}",
        f"{p['pred_dG']:+.2f}",
        f"{p['err']:+6.2f}",
        f"{p['p_wall']:+10.2f}",
    ]


def resolve_freesolv_identifier(name_or_stem: str, db: Dict[str, Any]) -> Optional[str]:
    """Resolves a material identifier or file stem to its FreeSolv ID strictly via database metadata."""
    if not name_or_stem or not db:
        return None
    raw = str(name_or_stem).strip()
    if raw in db:
        return raw
    stem = Path(raw).stem.strip()
    if stem in db:
        return stem
    q_lower = stem.lower().replace("_", " ").strip()
    q_norm = re.sub(r"[\s\-_]+", "", q_lower)
    for k, v in db.items():
        iupac = str(v.get("iupac", "")).lower().strip()
        if iupac and (
            iupac == q_lower
            or re.sub(r"[\s\-_]+", "", iupac) == q_norm
            or (q_lower.startswith("n ") and iupac == q_lower[2:].strip())
        ):
            return k
        if q_lower in {
            k.lower(),
            str(v.get("smiles", "")).strip().lower(),
            str(v.get("formula", "")).strip().lower(),
        } - {""}:
            return k
    return None


def load_pipeline_results(summary_path: Path) -> List[Dict[str, Any]]:
    """Loads pipeline_summary.jsonl results."""
    if not summary_path.exists():
        raise FileNotFoundError(f"Pipeline summary not found at {summary_path}")
    with open(summary_path, "r", encoding="utf-8") as f:
        return [json.loads(line.strip()) for line in f if line.strip()]


def find_latest_results_dir(base_dir: str = "runs") -> Optional[Path]:
    """Finds the most recent runs directory containing pipeline_summary.jsonl."""
    runs_dir = Path(base_dir)
    if not runs_dir.exists():
        return None
    summary_files = sorted(runs_dir.glob("**/pipeline_summary.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return summary_files[0].parent if summary_files else None


def _build_entry_index(
    entries: Sequence[SolvationBenchmarkEntry],
) -> Tuple[Dict[Tuple[str, str], SolvationBenchmarkEntry], Dict[str, List[SolvationBenchmarkEntry]]]:
    from dens_city.utils.solvents import normalize_solvent_name

    by_pair: Dict[Tuple[str, str], SolvationBenchmarkEntry] = {}
    by_solute: Dict[str, List[SolvationBenchmarkEntry]] = {}
    for e in entries:
        s_clean, sid_clean, solv = (
            _normalize_key(e.solute_name),
            _normalize_key(e.solute_id),
            normalize_solvent_name(e.solvent_name),
        )
        by_solute.setdefault(s_clean, []).append(e)
        if sid_clean != s_clean:
            by_solute.setdefault(sid_clean, []).append(e)
        by_pair[(sid_clean, solv)] = by_pair[(s_clean, solv)] = e
    return by_pair, by_solute


def _match_result_to_entry(
    record: Dict[str, Any],
    entries_by_pair: Dict[Tuple[str, str], SolvationBenchmarkEntry],
    entries_by_solute: Dict[str, List[SolvationBenchmarkEntry]],
) -> Optional[SolvationBenchmarkEntry]:
    from dens_city.utils.solvents import normalize_solvent_name

    raw_name = str(record.get("material_name", "")).upper()
    res_sid = str(record.get("solute_id", "")).upper()
    raw_solv = record.get("solvent_name") or record.get("solvent")
    res_solvent = normalize_solvent_name(raw_solv) if raw_solv else "VACUUM"

    keys = ([_normalize_key(res_sid)] if res_sid else []) + [_normalize_key(raw_name), raw_name]
    if m := _PAIR_PREFIX_RE.match(raw_name):
        keys.extend([_normalize_key(m.group(1)), _normalize_key(m.group(2))])

    for k in keys:
        if (k, res_solvent) in entries_by_pair:
            return entries_by_pair[(k, res_solvent)]
    for k in keys:
        for e in entries_by_solute.get(k, ()):
            if normalize_solvent_name(e.solvent_name) == res_solvent:
                return e
    return None


def compute_error_metrics(
    diffs: Sequence[float],
    expt: Optional[Sequence[float]] = None,
    pred: Optional[Sequence[float]] = None,
    baseline: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Computes global or grouped error statistics (MAE, RMSE, bias, variance, R, R^2)."""
    if not diffs:
        return {}
    arr = np.asarray(diffs, dtype=np.float64)
    abs_arr = np.abs(arr)
    stats: Dict[str, Any] = {
        "n": len(diffs),
        "mae": float(np.mean(abs_arr)),
        "rmse": float(np.sqrt(np.mean(np.square(arr)))),
        "bias": float(np.mean(arr)),
        "var_err": float(np.var(arr)),
        "std_err": float(np.std(arr)),
        "min_err": float(np.min(abs_arr)),
        "max_err": float(np.max(abs_arr)),
    }
    if expt is not None and pred is not None and len(expt) == len(pred):
        expt_arr, calc_arr = np.asarray(expt, dtype=np.float64), np.asarray(pred, dtype=np.float64)
        if len(expt_arr) > 1 and np.std(expt_arr) > 1e-6:
            stats["r_corr"] = float(np.corrcoef(expt_arr, calc_arr)[0, 1]) if np.std(calc_arr) > 1e-6 else 0.0
            ss_res, ss_tot = (
                float(np.sum((calc_arr - expt_arr) ** 2)),
                float(np.sum((expt_arr - np.mean(expt_arr)) ** 2)),
            )
            stats["r2"] = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
        else:
            stats["r_corr"] = 1.0 if len(expt_arr) == 1 else 0.0
            stats["r2"] = 1.0 if (len(expt_arr) == 1 and abs(calc_arr[0] - expt_arr[0]) < 1e-9) else 0.0
        if baseline is not None and len(baseline) == len(expt_arr):
            stats["baseline_mae"] = float(np.mean(np.abs(np.asarray(baseline, dtype=np.float64) - expt_arr)))
    return stats


def _render_verification_report(
    res_dir: Path,
    dataset: SolvationDataset,
    entries: Sequence[SolvationBenchmarkEntry],
    results: Sequence[Dict[str, Any]],
    n_success: int,
    matched_pairs: Sequence[Dict[str, Any]],
    stats: Dict[str, Any],
    class_errors: Dict[str, List[float]],
    solvent_errors: Dict[str, List[float]],
) -> str:
    from dens_city.utils.solvents import get_solvent_properties

    ds_upper = dataset.name.upper()
    if "SOLVATUM" in ds_upper or "SOLV@TUM" in ds_upper:
        title = "# End-to-End Simulation Verification & Solv@TUM (Solvatum) Multi-Solvent Validation Report"
    elif "FREESOLV" in ds_upper:
        title = "# End-to-End Simulation Verification & FreeSolv Validation Report"
    else:
        title = f"# End-to-End Simulation Verification & {dataset.name.title()} Validation Report"

    n_fail = len(results) - n_success
    lines = [
        title,
        "",
        f"- **Results Directory**: `{res_dir}` | **Database**: `{dataset.db_path or dataset.name}` ({len(entries)} entries)",
        f"- **Total Materials Evaluated**: {len(results)} | **Successful**: **{n_success} / {len(results)}** | **Failed**: **{n_fail}**",
        "",
        "## 1. Executive Summary & Verification Status",
        "",
        f"Evaluated {len(results)} materials across EOS, cDFT, Boltzmann conformer ensembling, and first-principles 3D COSMO-RS readouts.",
        "",
        "## 2. Statistical Metrics & Global Variance Analysis",
        "",
    ]
    if stats:
        metric_rows = [
            ["**Total Pairs Evaluated**", f"**{stats['n']}**", "Combinatorial matrix across evaluated solvents"],
            [
                "**Mean Absolute Error (MAE)**",
                f"**{stats['mae']:.3f} kcal/mol**",
                "Out-of-distribution average absolute error",
            ],
            [
                "**Root Mean Squared Error (RMSE)**",
                f"**{stats['rmse']:.3f} kcal/mol**",
                "Second moment penalty on residual spread",
            ],
            ["**Mean Signed Bias**", f"**{stats['bias']:+.3f} kcal/mol**", "Systematic global energy offset"],
            [
                "**Error Variance ($\\sigma_{\\rm err}^2$)**",
                f"**{stats['var_err']:.4f} (kcal/mol)²**",
                "Dispersion of prediction errors around mean bias",
            ],
            [
                "**Error Standard Deviation ($\\sigma_{\\rm err}$)**",
                f"**{stats['std_err']:.3f} kcal/mol**",
                "Standard deviation of residual distribution",
            ],
            ["**Maximum Absolute Error**", f"**{stats['max_err']:.3f} kcal/mol**", "Extreme peak outlier residual"],
            ["**Pearson Correlation ($R$)**", f"**{stats['r_corr']:.4f}**", "Linear correlation with experiment"],
            [
                "**Coefficient of Determination ($R^2$)**",
                f"**{stats['r2']:.4f}**",
                "Variance explained across solvent matrix",
            ],
        ]
        if "baseline_mae" in stats:
            metric_rows.append(
                ["**Baseline Model MAE**", f"**{stats['baseline_mae']:.3f} kcal/mol**", "Baseline reference error"]
            )
        lines.extend(
            format_markdown_table(
                ["Metric", "Value", "Statistical Description"], [":---", ":---:", ":---"], metric_rows
            )
        )
    else:
        lines.append("No matched solute-solvent pairs found in current run.")

    if class_errors or solvent_errors or "SOLVATUM" in ds_upper:
        cls_rows = [
            [
                f"`{s_cls}`",
                str(m["n"]),
                f"**{m['mae']:.3f}**",
                f"{m['rmse']:.3f}",
                f"{m['var_err']:.3f}",
                f"{m['max_err']:.3f}",
            ]
            for s_cls, errs in sorted(class_errors.items(), key=lambda x: len(x[1]), reverse=True)
            for m in (compute_error_metrics(errs),)
        ]
        lines.extend(["", "## 3. Performance Breakdown Across Solvent Chemical Classes", ""])
        lines.extend(
            format_markdown_table(
                [
                    "Solvent Class",
                    "Pairs",
                    "MAE (kcal/mol)",
                    "RMSE (kcal/mol)",
                    "Error Variance",
                    "Max Error (kcal/mol)",
                ],
                [":---", ":---:", ":---:", ":---:", ":---:", ":---:"],
                cls_rows,
            )
        )

        solv_rows = []
        for s_name, errs in sorted(solvent_errors.items(), key=lambda x: len(x[1]), reverse=True)[:25]:
            m, props = compute_error_metrics(errs), get_solvent_properties(s_name)
            solv_rows.append(
                [
                    f"`{s_name}`",
                    str(m["n"]),
                    f"{props.dielectric_constant if props else 0.0:.1f}",
                    f"**{m['mae']:.3f}**",
                    f"{m['rmse']:.3f}",
                    f"{m['max_err']:.3f}",
                ]
            )
        lines.extend(["", "## 4. Top Solvents Performance Summary", ""])
        lines.extend(
            format_markdown_table(
                ["Solvent", "Pairs", "$\\epsilon_r$", "MAE (kcal/mol)", "RMSE (kcal/mol)", "Max Error (kcal/mol)"],
                [":---", ":---:", ":---:", ":---:", ":---:", ":---:"],
                solv_rows,
            )
        )

    pair_hdr = [
        "Solute",
        "Solvent",
        "Class",
        "$\\Delta G_{\\rm solv}^{\\rm expt}$",
        "$\\Delta G_{\\rm solv}^{\\rm pred}$",
        "Error (kcal/mol)",
        "$P_{\\rm wall}$ (bar)",
    ]
    pair_aln = [":---", ":---", ":---", ":---:", ":---:", ":---:", ":---:"]
    by_err = sorted(matched_pairs, key=lambda x: x["abs_err"], reverse=True)
    lines.extend(
        [
            "",
            "## 5. Greatest and Least Absolute Errors Analysis",
            "",
            "### A. Top 25 Outliers (Greatest Absolute Error)",
            "",
        ]
    )
    lines.extend(format_markdown_table(pair_hdr, pair_aln, [_format_pair_row(p) for p in by_err[:25]]))
    lines.extend(["", "### B. Top 25 Most Accurate Predictions (Least Absolute Error)", ""])
    lines.extend(format_markdown_table(pair_hdr, pair_aln, [_format_pair_row(p) for p in reversed(by_err[-25:])]))

    batch_rows = [
        [
            f"{idx:02d}",
            f"`{r.get('material_name', '')}`",
            f"{r.get('num_sites', 0)}/128",
            f"{r.get('cdft_runtime_seconds', 0.0):6.3f}",
            f"{r.get('bg_runtime_seconds', 0.0):6.3f}",
            f"{r.get('runtime_seconds', 0.0):6.3f}",
            f"**{r.get('status', 'UNKNOWN')}**",
        ]
        for idx, r in enumerate(results, 1)
    ]
    lines.extend(["", "## 6. Comprehensive High-Throughput Batch Table", ""])
    lines.extend(
        format_markdown_table(
            ["#", "Material", "Sites", "cDFT Time (s)", "BG Time (s)", "Total Time (s)", "Status"],
            [":-:", ":---", ":---:", ":---:", ":---:", ":---:", ":---:"],
            batch_rows,
        )
    )
    lines.append("")
    return "\n".join(lines)


def verify_and_generate_benchmark_report(
    results_dir: Path | str,
    dataset: SolvationDataset,
    report_out: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Evaluates simulation results against a SolvationDataset and writes a Markdown validation report."""
    from dens_city.utils.solvents import get_solvent_properties

    res_dir = Path(results_dir)
    results = load_pipeline_results(res_dir / "pipeline_summary.jsonl" if res_dir.is_dir() else res_dir)
    entries = dataset.load_entries()
    rep_path = Path(report_out) if report_out else res_dir / f"e2e_{dataset.name}_verification_report.md"

    entries_by_pair, entries_by_solute = _build_entry_index(entries)
    n_success = sum(1 for r in results if r.get("status") in ("SUCCESS", "SUCCESS_CDFT_ONLY"))
    matched_pairs, expt_vals, calc_vals, baseline_vals, diff_vals = [], [], [], [], []
    class_errors: Dict[str, List[float]] = {}
    solvent_errors: Dict[str, List[float]] = {}

    for r in results:
        if (pred_dg := r.get("solvation_free_energy_kcal_mol")) is None:
            continue
        if (entry := _match_result_to_entry(r, entries_by_pair, entries_by_solute)) is None:
            continue
        err = pred_dg - entry.expt_dG_solv
        props = get_solvent_properties(entry.solvent_name)
        s_class = props.solvent_class if props else "other"
        matched_pairs.append(
            {
                "solute_name": entry.solute_name,
                "solvent": entry.solvent_name,
                "solvent_class": s_class,
                "expt_dG": entry.expt_dG_solv,
                "pred_dG": pred_dg,
                "abs_err": abs(err),
                "err": err,
                "p_wall": r.get("wall_pressure_bar", 0.0),
            }
        )
        expt_vals.append(entry.expt_dG_solv)
        calc_vals.append(pred_dg)
        diff_vals.append(err)
        if entry.calc_dG_solv is not None:
            baseline_vals.append(entry.calc_dG_solv)
        class_errors.setdefault(s_class, []).append(err)
        solvent_errors.setdefault(entry.solvent_name, []).append(err)

    stats_summary = compute_error_metrics(diff_vals, expt=expt_vals, pred=calc_vals, baseline=baseline_vals)
    report_content = _render_verification_report(
        res_dir, dataset, entries, results, n_success, matched_pairs, stats_summary, class_errors, solvent_errors
    )
    atomic_write_text(rep_path, report_content)
    print(f"Validation report written to: {rep_path}")
    return {
        "total_materials": len(results),
        "successful_runs": n_success,
        "failed_runs": len(results) - n_success,
        "matched_pairs": len(matched_pairs),
        "solvatum_matched": len(matched_pairs),
        "freesolv_matched": len(matched_pairs),
        "stats_summary": stats_summary,
        "report_path": str(rep_path),
    }


def verify_and_generate_solvatum_report(results_dir: Path, db_path: Path, report_out: Path) -> Dict[str, Any]:
    """Solvatum validation report entrypoint delegating to universal benchmark verifier."""
    from dens_city.utils.benchmark_dataset import get_benchmark_dataset

    return verify_and_generate_benchmark_report(
        results_dir, get_benchmark_dataset("solvatum", db_path=db_path), report_out
    )


def verify_pipeline_against_dataset(
    dataset: str = "freesolv",
    results_dir: Optional[str | Path] = None,
    database_path: Optional[str | Path] = None,
    report_out: Optional[str | Path] = None,
    run_e2e: bool = False,
    populate_all: bool = False,
    energy_engine: str = "egnn",
    batch_size: Optional[int] = None,
    eval_loocv: bool = True,
) -> int:
    """Unified entrypoint for benchmark verification across FreeSolv, Solvatum, and custom datasets."""
    from dens_city.utils.benchmark_dataset import get_benchmark_dataset

    ds = get_benchmark_dataset(dataset, db_path=database_path)
    if run_e2e:
        from dens_city.utils.pipeline import run_benchmark_dataset_pipeline
        from dens_city.utils.test_data_generator import generate_test_data

        test_data_dir = Path("data/test_data")
        mol2_files = list(test_data_dir.glob("*.mol2")) if test_data_dir.exists() else []
        if not mol2_files or (populate_all and len(mol2_files) < 600):
            generate_test_data(
                populate_entire_freesolv=(ds.name == "freesolv" and populate_all),
                populate_entire_solvatum=(ds.name == "solvatum" and populate_all),
                dataset=ds.name,
            )
        engine_use = energy_engine if energy_engine in ("egnn", "classical") else "egnn"
        effective_bs = batch_size if batch_size is not None else 64
        out_dir = run_benchmark_dataset_pipeline(
            dataset=str(dataset),
            database_path=database_path,
            results_dir=results_dir,
            energy_engine=engine_use,
            batch_size=effective_bs,
            eval_loocv=eval_loocv,
        )
        if not results_dir:
            results_dir = out_dir

    res_dir = Path(results_dir) if results_dir else find_latest_results_dir()
    if res_dir is None:
        fallback = Path("runs/e2e_all_20_molecules")
        if not fallback.exists():
            print("Error: No simulation results found in runs/. Run with --run-e2e to execute simulation first.")
            return 1
        res_dir = fallback

    rep_p = Path(report_out) if report_out else Path(f"data/e2e_{ds.name}_verification_report.md")
    stats = verify_and_generate_benchmark_report(results_dir=res_dir, dataset=ds, report_out=rep_p)
    sm = stats.get("stats_summary", {})
    pass_pct = 100.0 * stats["successful_runs"] / max(1, stats["total_materials"])
    print(
        f"[{ds.name.upper()}] Verified {stats['successful_runs']}/{stats['total_materials']} ({pass_pct:.1f}%) | report={stats['report_path']}"
    )
    if sm:
        print(
            f"  n={sm.get('n', 0)} MAE={sm.get('mae', 0.0):.3f} RMSE={sm.get('rmse', 0.0):.3f} bias={sm.get('bias', 0.0):+.3f} max={sm.get('max_err', 0.0):.3f} R={sm.get('r_corr', 0.0):.4f} R2={sm.get('r2', 0.0):.4f}"
        )
    return 0
