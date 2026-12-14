"""Offline benchmark verification and pre-merge ratchet CI tooling for dens-city."""

from dens_city.benchmarks.ratchet_gate import (
    DEFAULT_BASELINE_PATH,
    evaluate_solvatum_metrics,
    evaluate_solvatum_ratchet_gate,
    extract_metrics_from_results_dir,
    load_ratchet_baseline,
    ratchet_baseline,
    save_ratchet_baseline,
    update_readme_benchmark_table,
)
from dens_city.benchmarks.verification import (
    compute_error_metrics,
    find_latest_results_dir,
    format_markdown_table,
    load_pipeline_results,
    resolve_freesolv_identifier,
    verify_and_generate_benchmark_report,
    verify_and_generate_solvatum_report,
    verify_pipeline_against_dataset,
)

__all__ = [
    "DEFAULT_BASELINE_PATH",
    "compute_error_metrics",
    "evaluate_solvatum_metrics",
    "evaluate_solvatum_ratchet_gate",
    "extract_metrics_from_results_dir",
    "find_latest_results_dir",
    "format_markdown_table",
    "load_pipeline_results",
    "load_ratchet_baseline",
    "ratchet_baseline",
    "resolve_freesolv_identifier",
    "save_ratchet_baseline",
    "update_readme_benchmark_table",
    "verify_and_generate_benchmark_report",
    "verify_and_generate_solvatum_report",
    "verify_pipeline_against_dataset",
]
