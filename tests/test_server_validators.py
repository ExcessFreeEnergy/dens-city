"""Tests for the surviving chemical intake validators, semantic diagnostics, and Pydantic models in dens_city.server."""

from __future__ import annotations

from pathlib import Path

import yaml

from dens_city.server.diagnostics import translate_exception_to_semantic_error
from dens_city.server.models import JobStatus, JobType
from dens_city.server.validators import (
    validate_single_smiles,
    validate_smiles_list,
    validate_target_spec_dict,
)


def test_valid_smiles_validation() -> None:
    valid_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "C(CO)(CO)(CO)CO",
        "c1ccc(cc1)N(c2ccccc2)c3ccccc3",
    ]
    is_valid, invalid_entries = validate_smiles_list(valid_smiles)
    assert is_valid is True
    assert len(invalid_entries) == 0


def test_invalid_valence_and_unclosed_ring_rejection() -> None:
    err_val = validate_single_smiles("C=C(C)(C)(C)C")
    assert err_val is not None
    assert "valence" in err_val.reason.lower() or "violation" in err_val.reason.lower()

    err_ring = validate_single_smiles("c1ccccc")
    assert err_ring is not None
    assert "invalid" in err_ring.reason.lower()

    assert validate_single_smiles("[Ar]") is None


def test_target_spec_and_real_yaml_specs_validation() -> None:
    valid_spec = {
        "group_name": "shoe_sole_elastomer",
        "rl_reward_targets": {
            "target_elasticity": 0.95,
            "min_wall_pressure_bar": 15.0,
            "max_molecular_weight": 500.0,
        },
    }
    is_valid, errors = validate_target_spec_dict(valid_spec)
    assert is_valid is True and len(errors) == 0

    invalid_spec = {
        "group_name": "broken_spec",
        "rl_reward_targets": {
            "max_molecular_weight": -100.0,
            "min_wall_pressure_bar": -5.0,
        },
    }
    is_valid, errors = validate_target_spec_dict(invalid_spec)
    assert is_valid is False and len(errors) >= 2

    yaml_files = list(Path("tests/data").glob("*.yaml"))
    assert len(yaml_files) >= 5
    for y_file in yaml_files:
        spec_data = yaml.safe_load(y_file.read_text(encoding="utf-8"))
        ok, errs = validate_target_spec_dict(spec_data)
        assert ok is True, f"Reference spec {y_file.name} failed validation: {errs}"


def test_semantic_error_translation_and_enums() -> None:
    assert JobStatus.COMPLETED.value == "COMPLETED"
    assert JobType.FULL_PIPELINE.value == "FULL_PIPELINE"

    oom_err = translate_exception_to_semantic_error(RuntimeError("CUDA out of memory"), stage_name="egnn")
    assert oom_err.error_code == "CUDA_OUT_OF_MEMORY"

    val_err = translate_exception_to_semantic_error(ValueError("Invalid SMILES valence"), stage_name="intake")
    assert val_err.error_code == "CHEMICAL_VALENCE_VIOLATION"
