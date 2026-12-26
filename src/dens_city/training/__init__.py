"""
Composable Pure Quantum Charge Training & Static Dataset Packing Subpackage.

Delta-KRR empirical residual memorization has been permanently removed.
"""

from dens_city.training.charge_trainer import (
    EpochMetrics,
    QuantumChargeTrainer,
    compute_charge_loss,
    cosine_lr_schedule,
    readout_charges_from_hidden,
    run_train_charges,
)
from dens_city.training.dataset import (
    ChargeTrainingConfig,
    ContiguousPackedDataset,
    SolvationDatasetProvider,
    pack_materials_to_numpy,
    pack_training_dataset,
)

__all__ = [
    "ChargeTrainingConfig",
    "ContiguousPackedDataset",
    "EpochMetrics",
    "QuantumChargeTrainer",
    "SolvationDatasetProvider",
    "compute_charge_loss",
    "cosine_lr_schedule",
    "pack_materials_to_numpy",
    "pack_training_dataset",
    "readout_charges_from_hidden",
    "run_train_charges",
]
