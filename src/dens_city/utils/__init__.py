"""
Utility and orchestration modules for dens-city.
Foundation leaf modules (`materials`, `mol2`, `thermo`, `solvents`) load with zero upward imports;
orchestration/generator exports resolve lazily via PEP 562 `__getattr__` to prevent circular imports.
"""

from __future__ import annotations

import importlib
from typing import Any

from dens_city.utils.materials import (
    AtomSite,
    Material,
    MolecularBatch,
)
from dens_city.utils.mol2 import (
    MaterialLoader,
    format_mol2,
    parse_mol2_block,
)
from dens_city.utils.thermo import (
    compute_bmcsl_cavity_free_energy,
    compute_bulk_pressure,
    compute_nonpolar_solvation_kcal,
    compute_py_excess_mu,
    compute_wca_dispersion_integral,
    solve_bulk_density_from_chemical_potential,
    solve_bulk_density_from_pressure,
)

_LAZY_EXPORTS: dict[str, str] = {
    "FunnelRanker": "dens_city.utils.funnel_ranker",
    "embed_and_export_parallel": "dens_city.utils.library_generator",
    "embed_conformers": "dens_city.utils.library_generator",
    "export_dataset": "dens_city.utils.library_generator",
    "format_tripos_mol2": "dens_city.utils.library_generator",
    "generate_forcefield_database": "dens_city.utils.library_generator",
    "generate_library": "dens_city.utils.library_generator",
    "load_spec": "dens_city.utils.library_generator",
    "run_library_generator": "dens_city.utils.library_generator",
    "AsyncArtifactWriter": "dens_city.utils.pipeline",
    "AsyncBatchPrefetcher": "dens_city.utils.pipeline",
    "MaterialPipelineResult": "dens_city.utils.pipeline",
    "MaterialPipelineTask": "dens_city.utils.pipeline",
    "PipelineStatus": "dens_city.utils.pipeline",
    "clean_device_memory": "dens_city.utils.pipeline",
    "execute_prepared_batch": "dens_city.utils.pipeline",
    "process_material_task": "dens_city.utils.pipeline",
    "run_benchmark_dataset_pipeline": "dens_city.utils.pipeline",
    "save_flow_weights": "dens_city.utils.pipeline",
    "write_xyz_trajectory": "dens_city.utils.pipeline",
    "generate_test_data": "dens_city.utils.test_data_generator",
    "verify_and_extract_freesolv": "dens_city.utils.test_data_generator",
}


def __getattr__(name: str) -> Any:
    if module_name := _LAZY_EXPORTS.get(name):
        value = getattr(importlib.import_module(module_name), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Material",
    "AtomSite",
    "MolecularBatch",
    "MaterialLoader",
    "format_mol2",
    "parse_mol2_block",
    "compute_wca_dispersion_integral",
    "compute_py_excess_mu",
    "compute_bulk_pressure",
    "compute_bmcsl_cavity_free_energy",
    "compute_nonpolar_solvation_kcal",
    "solve_bulk_density_from_pressure",
    "solve_bulk_density_from_chemical_potential",
    *_LAZY_EXPORTS,
]
