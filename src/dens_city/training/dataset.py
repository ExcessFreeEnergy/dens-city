"""
Static Contiguous Training Dataset Packer & Configuration.
Loads molecular datasets into static GPU-resident ContiguousPackedDataset buffers
with @TinyJit-precomputed Generalized Born descriptors, cached trunk embeddings,
and deterministic thermal conformer ensembles.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Protocol, Sequence, Tuple

import numpy as np
from tinygrad import Context, Tensor, TinyJit, dtypes

from dens_city.boltzmann.egnn import EGNNForceField
from dens_city.cdft.generalized_born import GeneralizedBornSolvation
from dens_city.utils.benchmark_dataset import (
    find_repo_root,
    get_benchmark_dataset,
    resolve_external_roots,
    resolve_freesolv_db,
)
from dens_city.utils.materials import Material
from dens_city.utils.mol2 import MaterialLoader

logger = logging.getLogger(__name__)


@dataclass
class ChargeTrainingConfig:
    epochs: int = 1000
    warmup_epochs: int = 50
    lr_head: float = 8e-4
    lr_trunk: float = 2e-5
    lr_min: float = 1e-7
    batch_size: int = 32
    huber_delta: float = 2.5
    lambda_l2: float = 0.02
    lambda_vdw: float = 0.002
    lambda_global: float = 0.0005
    max_delta_q: float = 0.25
    max_delta_vdw: float = 3.5
    max_delta_global: float = 25.0
    n_particles: int = 128
    hidden_dim: int = 128
    num_layers: int = 7
    n_conformers: int = 8
    dielectric_constant: float = 78.4
    weights_out: str = "data/checkpoints/egnn_charges_trained.npz"
    database_path: str = "FreeSolv/database.pickle"
    mol2_dir: str = "data/mol2files_gaff"


@dataclass
class ContiguousPackedDataset:
    coords: Tensor
    atomic_numbers: Tensor
    atom_mask: Tensor
    base_charges: Tensor
    total_charges: Tensor
    vdw_energies: Tensor
    expt_energies: Tensor
    solvent_features: Tensor
    cached_h: Optional[Tensor] = None
    coords_ensemble: Optional[Tensor] = None
    material_names: List[str] = field(default_factory=list)
    num_real_molecules: int = 0
    total_padded_molecules: int = 0
    s_conformers: int = 1


class SolvationDatasetProvider(Protocol):
    """Minimal provider seam for injecting benchmark or custom datasets into ChargeTrainer."""

    def load_entries(self) -> Sequence[Any]: ...
    def get_material(self, solute_id: str) -> Optional[Material]: ...


def pack_materials_to_numpy(
    materials: Sequence[Material], total_slots: int, n_particles: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack Material objects into zero-padded static (total_slots, N, ...) NumPy arrays."""
    coords = np.zeros((total_slots, n_particles, 3), dtype=np.float32)
    z = np.zeros((total_slots, n_particles), dtype=np.float32)
    mask = np.zeros((total_slots, n_particles, 1), dtype=np.float32)
    base_q = np.zeros((total_slots, n_particles), dtype=np.float32)
    tot_q = np.zeros((total_slots, 1, 1), dtype=np.float32)
    for i, mat in enumerate(materials[:total_slots]):
        n_sites = min(n_particles, mat.num_sites)
        for s_idx, site in enumerate(mat.sites[:n_sites]):
            coords[i, s_idx] = (site.x, site.y, site.z)
            z[i, s_idx] = getattr(site, "atomic_number", 6)
            mask[i, s_idx, 0] = 1.0
        if mat.base_charges:
            base_q[i, :n_sites] = mat.base_charges[:n_sites]
        tot_q[i, 0, 0] = float(mat.total_charge)
    return coords, z, mask, base_q, tot_q


def _load_records(
    config: ChargeTrainingConfig, loader: MaterialLoader, dataset_provider: Optional[SolvationDatasetProvider]
) -> List[Tuple[Material, float, float]]:
    if dataset_provider is not None:
        provider: SolvationDatasetProvider = dataset_provider
        custom_mol2_dir: Optional[Path] = None
    else:
        repo_root = find_repo_root()
        roots = resolve_external_roots(repo_root)
        db_path = next(
            (
                c
                for c in (
                    Path(config.database_path),
                    *(r / config.database_path for r in roots),
                    resolve_freesolv_db(repo_root),
                )
                if c.exists()
            ),
            resolve_freesolv_db(repo_root),
        )
        provider, custom_mol2_dir = (
            get_benchmark_dataset("freesolv", db_path=db_path, repo_root=repo_root),
            (Path(config.mol2_dir) if config.mol2_dir else None),
        )

    entries, records = provider.load_entries(), []
    for entry in entries:
        try:
            mat = (
                loader.load_material(str(p))
                if (custom_mol2_dir is not None and (p := custom_mol2_dir / f"{entry.solute_id}.mol2").exists())
                else None
            )
            mat = mat or provider.get_material(entry.solute_id) or loader.load_material(entry.solute_id)
            if mat is None or mat.num_sites == 0:
                continue
            if dataset_provider is None or not mat.base_charges:
                mat.compute_topological_base_charges(kappa=0.10, q_max=0.50)
            props = getattr(entry, "properties", {}) or {}
            vdw = (
                float(props["calc_vdw"])
                if "calc_vdw" in props
                else float(
                    mat.compute_solvation_in_solvent(solvent=getattr(entry, "solvent_name", "water"))
                    if hasattr(mat, "compute_solvation_in_solvent")
                    else getattr(mat, "solvation_free_energy_kcal_mol", 0.0)
                )
            )
            records.append((mat, vdw, float(entry.expt_dG_solv)))
        except Exception as exc:
            logger.warning("Skipping entry %s during dataset packing: %s", entry.solute_id, exc)

    if dataset_provider is None and not any(mat.name == "water" for mat, _, _ in records):
        if (
            water := next((e for e in entries if e.smiles == "O" or e.solute_name.lower() == "water"), None)
        ) is not None:
            try:
                mw = loader.load_material("water")
                mw.compute_topological_base_charges(kappa=0.10, q_max=0.50)
                records.append((mw, float(mw.compute_solvation_in_solvent(solvent="water")), float(water.expt_dG_solv)))
            except Exception as exc:
                logger.warning("Failed to add FreeSolv water anchor: %s", exc)
    return records


def pack_training_dataset(
    config: ChargeTrainingConfig,
    ff: EGNNForceField,
    gb: GeneralizedBornSolvation,
    loader: MaterialLoader,
    dataset_provider: Optional[SolvationDatasetProvider] = None,
) -> ContiguousPackedDataset:
    """Load, pad, and realize a ContiguousPackedDataset with @TinyJit-cached trunk hidden states."""
    records = _load_records(config, loader, dataset_provider)
    B, N, num_real = config.batch_size, config.n_particles, len(records)
    total_padded = ((num_real + B - 1) // B) * B
    materials = [mat for mat, _, _ in records]
    coords_np, z_np, mask_np, bq_np, tot_q_np = pack_materials_to_numpy(materials, total_padded, N)
    vdw_np = np.array([v for _, v, _ in records] + [0.0] * (total_padded - num_real), dtype=np.float32)
    expt_np = np.array([e for _, _, e in records] + [0.0] * (total_padded - num_real), dtype=np.float32)
    names = [m.name for m in materials] + [f"pad_dummy_{i}" for i in range(num_real, total_padded)]

    coords_t, z_t, mask_t, bq_t, tot_q_t, vdw_t, expt_t = (
        Tensor(coords_np),
        Tensor(z_np),
        Tensor(mask_np),
        Tensor(bq_np),
        Tensor(tot_q_np),
        Tensor(vdw_np),
        Tensor(expt_np),
    )
    Tensor.realize(coords_t, z_t, mask_t, bq_t, tot_q_t, vdw_t, expt_t)

    sf_np, h_np = (
        np.zeros((total_padded, N, 4), dtype=np.float32),
        np.zeros((total_padded, N, config.hidden_dim), dtype=np.float32),
    )
    if total_padded > 0:
        idx_buf, sf_buf, h_buf = (
            Tensor(np.arange(B, dtype=np.int32)),
            Tensor.zeros(B, N, 4, dtype=dtypes.float32),
            Tensor.zeros(B, N, config.hidden_dim, dtype=dtypes.float32),
        )
        Tensor.realize(idx_buf, sf_buf, h_buf)

        @TinyJit
        @Context(TRAINING=0)
        def _precompute_chunk(c_all: Tensor, z_all: Tensor, m_all: Tensor, bq_all: Tensor, idx: Tensor) -> None:
            c_c, z_c, m_c, bq_c = c_all[idx], z_all[idx], m_all[idx], bq_all[idx]
            sf_c = gb.compute_solvent_descriptors(c_c, z_c, m_c, base_charges=bq_c).detach()
            x_p, z_p, a_m, _, e_m = ff._prepare_inputs(c_c, z_c, m_c, None)
            Tensor.realize(
                sf_buf.assign(sf_c),
                h_buf.assign(ff._forward_trunk(x_p, z_p, a_m, e_m, collect_intermediates=False)[0].detach()),
            )

        for start in range(0, total_padded, B):
            idx_buf.assign(Tensor(np.arange(start, start + B, dtype=np.int32))).realize()
            _precompute_chunk(coords_t, z_t, mask_t, bq_t, idx_buf)
            sf_np[start : start + B], h_np[start : start + B] = sf_buf.numpy(), h_buf.numpy()

    s_conf = config.n_conformers
    coords_ens_np = np.zeros((total_padded, s_conf, N, 3), dtype=np.float32)
    rng = np.random.default_rng(42)
    coords_ens_np[:, 0] = coords_np
    for k in range(1, s_conf):
        coords_ens_np[:, k] = coords_np + rng.normal(0.0, 0.05, (total_padded, N, 3)).astype(np.float32) * mask_np
    sf_t, h_t, coords_ens_t = Tensor(sf_np), Tensor(h_np), Tensor(coords_ens_np)
    Tensor.realize(sf_t, h_t, coords_ens_t)

    return ContiguousPackedDataset(
        coords=coords_t,
        atomic_numbers=z_t,
        atom_mask=mask_t,
        base_charges=bq_t,
        total_charges=tot_q_t,
        vdw_energies=vdw_t,
        expt_energies=expt_t,
        solvent_features=sf_t,
        cached_h=h_t,
        coords_ensemble=coords_ens_t,
        material_names=names,
        num_real_molecules=num_real,
        total_padded_molecules=total_padded,
        s_conformers=s_conf,
    )
