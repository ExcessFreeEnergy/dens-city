"""
dens_city.swarm: Stage 1 Multi-Objective RL Swarm environment for molecular patterning and 5-stage generative funnel.
"""

from __future__ import annotations

import importlib
from typing import Any

from dens_city.swarm.env import CDFTSwarmEnv
from dens_city.swarm.spec_loader import SwarmSpecLoader

_LAZY_EXPORTS: dict[str, str] = {
    "compute_batch_diversity": "dens_city.swarm.evaluator",
    "evaluate_all_swarm_specs": "dens_city.swarm.evaluator",
    "evaluate_molecule_chemistry": "dens_city.swarm.evaluator",
    "run_spec_rl_stage": "dens_city.swarm.evaluator",
    "run_all_specs_funnel_benchmark": "dens_city.swarm.funnel",
    "run_generative_funnel": "dens_city.swarm.funnel",
    "MolecularActionDecoder": "dens_city.swarm.policy",
    "MolecularPortEncoder": "dens_city.swarm.policy",
    "MolecularSwarmPolicy": "dens_city.swarm.policy",
    "SwarmCandidateSampler": "dens_city.swarm.sampler",
    "CurriculumSweepRunner": "dens_city.swarm.sweep",
    "run_curriculum_sweep": "dens_city.swarm.sweep",
    "SwarmCurriculumManager": "dens_city.swarm.trainer",
    "SwarmPuffeRLTrainer": "dens_city.swarm.trainer",
    "VectorizedSwarmEnv": "dens_city.swarm.trainer",
    "train_swarm_policy": "dens_city.swarm.trainer",
}


def __getattr__(name: str) -> Any:
    if module_name := _LAZY_EXPORTS.get(name):
        value = getattr(importlib.import_module(module_name), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CDFTSwarmEnv",
    "SwarmSpecLoader",
    *_LAZY_EXPORTS,
]
