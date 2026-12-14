"""Consolidated CPU unit tests for Solvatum/Generic datasets, verification matching, and ratchet gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from dens_city.benchmarks.ratchet_gate import (
    evaluate_solvatum_metrics,
    extract_metrics_from_results_dir,
    ratchet_baseline,
    save_ratchet_baseline,
)
from dens_city.benchmarks.verification import (
    resolve_freesolv_identifier,
    verify_and_generate_benchmark_report,
    verify_and_generate_solvatum_report,
)
from dens_city.utils.benchmark_dataset import (
    GenericFileAdapter,
    SolvationBenchmarkEntry,
    SolvationDataset,
    get_benchmark_dataset,
)


def _mock_baseline() -> dict[str, Any]:
    return {
        "benchmark": "solvatum",
        "total_materials": 5952,
        "total_wall_time_seconds": 1656.11,
        "materials_per_second": 3.5939,
        "mae_kcal_mol": 0.7814,
        "rmse_kcal_mol": 1.1284,
        "max_allowed_slowdown_ratio": 1.10,
        "ratchet_history": [
            {
                "timestamp": "2026-09-17T16:55:52Z",
                "commit": "e242012",
                "total_wall_time_seconds": 1656.11,
                "mae_kcal_mol": 0.7814,
                "rmse_kcal_mol": 1.1284,
                "note": "Initial",
            }
        ],
    }


def test_generic_csv_tsv_jsonl_sdf_and_solvatum_datasets(tmp_path: Path) -> None:
    """SolvationDataset parses CSV, TSV, JSONL, SMILES->3D, cold SDF conformers, and dispatches factory routes cleanly."""
    csv_f = tmp_path / "custom.csv"
    csv_f.write_text(
        "compound_id,compound_name,smiles,solvent,expt_dG,error\nc1,Ethanol,CCO,water,-5.05,0.15\nc2,Benzene,c1ccccc1,cyclohexane,-6.80,0.20\n",
        encoding="utf-8",
    )
    ds_csv = get_benchmark_dataset(str(csv_f))
    assert isinstance(ds_csv, SolvationDataset) and isinstance(ds_csv.adapter, GenericFileAdapter)
    entries = ds_csv.load_entries()
    assert (
        len(entries) == 2
        and entries[0].solvent_name == "WATER"
        and entries[0].solvent_dielectric == pytest.approx(78.4, rel=1e-2)
    )
    mat_smi = ds_csv.get_material("c1")
    assert mat_smi is not None and mat_smi.num_sites == 9

    tsv_f = tmp_path / "custom.tsv"
    tsv_f.write_text("id\tname\tsmiles\texpt\nm1\tMol1\tCC\t1.5\n", encoding="utf-8")
    assert get_benchmark_dataset(str(tsv_f)).load_entries()[0].solute_id == "m1"

    jsonl_f = tmp_path / "custom.jsonl"
    jsonl_f.write_text(
        '{"id":"mol_a","name":"MeOH","smiles":"CO","solvent_name":"WATER","dg_solv":-5.1}\n', encoding="utf-8"
    )
    assert get_benchmark_dataset(str(jsonl_f)).load_entries()[0].expt_dG_solv == pytest.approx(-5.1)

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    mol.SetProp("_Name", "eth_1")
    mol.SetProp("expt", "-5.0")
    sdf_f = tmp_path / "cold.sdf"
    with Chem.SDWriter(str(sdf_f)) as w:
        w.write(mol)
    mat_cold = get_benchmark_dataset(str(sdf_f)).get_material("eth_1")
    assert mat_cold is not None and mat_cold.sites[0].x == pytest.approx(
        mol.GetConformer().GetAtomPosition(0).x, abs=1e-3
    )

    assert get_benchmark_dataset("freesolv").get_unique_solvents() == ["WATER"]
    ds_solv = get_benchmark_dataset("solvatum")
    if ds_solv.db_path.exists():
        cold_m = ds_solv.get_material("000")
        ds_warm = get_benchmark_dataset("solvatum")
        ds_warm.load_entries()
        assert cold_m is not None and cold_m.identifier == ds_warm.get_material("000").identifier
        assert len(ds_solv.get_unique_solvents()) > 100
    with pytest.raises(ValueError):
        get_benchmark_dataset("non_existent_dataset")


def test_verification_strict_matching_and_freesolv_lookup(tmp_path: Path) -> None:
    """Verification matches exact compound names without substring false hits and generates Solvatum reports."""
    mock_db = {
        "mobley_12345": {"iupac": "methane", "smiles": "C", "formula": "CH4"},
        "mobley_67890": {"iupac": "ethanol", "smiles": "CCO", "formula": "C2H6O"},
    }
    assert resolve_freesolv_identifier("Methane", mock_db) == "mobley_12345"
    assert resolve_freesolv_identifier("mobley_12345", mock_db) == "mobley_12345"
    assert resolve_freesolv_identifier("benzene", mock_db) is None

    class _StubDS:
        name, db_path = "stub", None

        def load_entries(self) -> list[SolvationBenchmarkEntry]:
            return [
                SolvationBenchmarkEntry(
                    solute_id="m1",
                    solute_name="benzene",
                    solvent_name="WATER",
                    solvent_dielectric=78.4,
                    expt_dG_solv=-0.87,
                    smiles="c1ccccc1",
                )
            ]

    (tmp_path / "pipeline_summary.jsonl").write_text(
        json.dumps(
            {
                "material_name": "benzene",
                "status": "SUCCESS",
                "solvation_free_energy_kcal_mol": -1.00,
                "solvent_name": "water",
            }
        )
        + "\n"
        + json.dumps(
            {
                "material_name": "chlorobenzene",
                "status": "SUCCESS",
                "solvation_free_energy_kcal_mol": -1.25,
                "solvent_name": "water",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = verify_and_generate_benchmark_report(tmp_path, _StubDS(), report_out=tmp_path / "rep.md")  # type: ignore[arg-type]
    assert (
        out["total_materials"] == 2
        and out["matched_pairs"] == 1
        and out["stats_summary"]["mae"] == pytest.approx(0.13, abs=1e-6)
    )

    ds_solv = get_benchmark_dataset("solvatum")
    if ds_solv.db_path.exists():
        (tmp_path / "solv" / "pipeline_summary.jsonl").parent.mkdir(parents=True)
        (tmp_path / "solv" / "pipeline_summary.jsonl").write_text(
            json.dumps(
                {
                    "material_name": "solvatum_000_helium",
                    "status": "SUCCESS",
                    "solvation_free_energy_kcal_mol": 2.15,
                    "wall_pressure_bar": 12.5,
                    "num_sites": 1,
                    "cdft_runtime_seconds": 0.01,
                    "bg_runtime_seconds": 0.02,
                    "runtime_seconds": 0.03,
                    "solvent_name": "HEXADECANE",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        rep = verify_and_generate_solvatum_report(
            results_dir=tmp_path / "solv", db_path=ds_solv.db_path, report_out=tmp_path / "solv_rep.md"
        )
        assert rep["successful_runs"] == 1 and (tmp_path / "solv_rep.md").exists()


@pytest.mark.parametrize(
    ("cand", "exp_passed", "exp_verdict", "exp_ratchet"),
    [
        (
            {"total_wall_time_seconds": 1500.0, "mae_kcal_mol": 0.7750, "rmse_kcal_mol": 1.1200},
            True,
            "PASSED_EQUAL_OR_FASTER",
            True,
        ),
        (
            {"total_wall_time_seconds": 1200.0, "mae_kcal_mol": 0.8200, "rmse_kcal_mol": 1.2000},
            False,
            "REJECTED_ACCURACY_DEGRADED",
            False,
        ),
        (
            {"total_wall_time_seconds": 1900.0, "mae_kcal_mol": 0.5000, "rmse_kcal_mol": 0.7000},
            False,
            "REJECTED_SPEED_CEILING",
            False,
        ),
        (
            {"total_wall_time_seconds": 1738.9, "mae_kcal_mol": 0.7500, "rmse_kcal_mol": 1.1000},
            True,
            "PASSED_ACCURACY_TRADEOFF",
            True,
        ),
        (
            {"total_wall_time_seconds": 1738.9, "mae_kcal_mol": 0.7814, "rmse_kcal_mol": 1.1284},
            False,
            "REJECTED_SLOWER_WITHOUT_ACCURACY_IMPROVEMENT",
            False,
        ),
        (
            {"total_wall_time_seconds": float("nan"), "mae_kcal_mol": 0.5000, "rmse_kcal_mol": 0.7000},
            False,
            "REJECTED_NON_FINITE_METRICS",
            False,
        ),
        (
            {"total_wall_time_seconds": 900.0, "mae_kcal_mol": 0.7800, "rmse_kcal_mol": 1.2500},
            False,
            "REJECTED_ACCURACY_DEGRADED",
            False,
        ),
    ],
)
def test_ratchet_gate_decision_table_and_persistence(
    tmp_path: Path, cand: dict[str, float], exp_passed: bool, exp_verdict: str, exp_ratchet: bool
) -> None:
    """Ratchet gate enforces speed/accuracy/RMSE invariants across all decision regimes and persists cleanly."""
    base = _mock_baseline()
    res = evaluate_solvatum_metrics(cand, base)
    assert res["passed"] is exp_passed and res["verdict"] == exp_verdict and res["should_ratchet"] is exp_ratchet
    updated, ratcheted = ratchet_baseline(base, cand, commit_hash="abc1234", note="test")
    assert ratcheted is exp_ratchet
    if ratcheted:
        b_path = tmp_path / "baseline.json"
        save_ratchet_baseline(updated, b_path)
        expected_time = min(base["total_wall_time_seconds"], cand["total_wall_time_seconds"])
        assert json.loads(b_path.read_text(encoding="utf-8"))["total_wall_time_seconds"] == pytest.approx(expected_time)


def test_ratchet_gate_extract_metrics_from_results_dir(tmp_path: Path) -> None:
    """extract_metrics_from_results_dir reads batch_metadata.json wall time and Solvatum summary stats."""
    ds_solv = get_benchmark_dataset("solvatum")
    if not ds_solv.db_path.exists():
        return
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "batch_metadata.json").write_text(
        json.dumps({"total_wall_time_seconds": 12.3, "materials_per_second": 4.2}),
        encoding="utf-8",
    )
    (run_dir / "pipeline_summary.jsonl").write_text(
        json.dumps(
            {
                "material_name": "solvatum_000_helium",
                "status": "SUCCESS",
                "solvation_free_energy_kcal_mol": 2.15,
                "wall_pressure_bar": 12.5,
                "num_sites": 1,
                "cdft_runtime_seconds": 0.01,
                "bg_runtime_seconds": 0.02,
                "runtime_seconds": 0.03,
                "solvent_name": "HEXADECANE",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    extracted = extract_metrics_from_results_dir(run_dir, db_path=ds_solv.db_path, report_out=tmp_path / "rep.md")
    assert extracted["total_wall_time_seconds"] == pytest.approx(12.3)
    assert extracted["solvatum_matched"] == 1
