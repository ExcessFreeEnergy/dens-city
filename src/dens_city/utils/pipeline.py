"""
High-throughput batch pipeline execution logic for dens-city.
Encapsulates single-material and batched execution (cDFT screening -> Spatial Prior ->
Boltzmann Generator -> EGNN/3D COSMO-RS Readouts -> Async Artifact Export).
"""

from __future__ import annotations

import gc
import io
import logging
import math
import multiprocessing
import os
import queue
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tinygrad import Tensor, dtypes, nn

from dens_city.boltzmann.bijectors import Base2CartesianFlow
from dens_city.boltzmann.energy import EGNNMicroscopicEnergy, MicroscopicEnergy
from dens_city.boltzmann.generator import BoltzmannGenerator
from dens_city.boltzmann.prior import CDFTBaseDistribution
from dens_city.cdft.cdft import BatchedTinyCDFT, TinyCDFT
from dens_city.cdft.kernels import KernelBuilder
from dens_city.runtime_helpers import atomic_save_npy, atomic_save_npz, atomic_write_text, clear_param_grads
from dens_city.utils.materials import Material, MolecularBatch, _build_adjacency
from dens_city.utils.mol2 import MaterialLoader

_logger = logging.getLogger(__name__)
_GLOBAL_CACHE_LOCK = threading.Lock()
_GLOBAL_EGNN_MODEL: Optional[Any] = None
_GLOBAL_GB_SOLVERS: Dict[float, Any] = {}
_GLOBAL_FLOW_GENERATOR: Optional[Any] = None
_GLOBAL_SOLVENT_CACHE: Dict[Tuple[str, float], Tuple[Any, ...]] = {}
_GLOBAL_SOLUTE_CONFORMER_CACHE: Dict[Tuple[str, int, int, Tuple[int, ...], float, float], Tuple[Any, ...]] = {}
_GLOBAL_SOLVATION_PAIR_CACHE: Dict[Tuple[str, Tuple[int, ...], float, float, str, float, str], Tuple[float, float]] = {}


def _safe_makedirs_for_file(filepath: str) -> None:
    if parent := os.path.dirname(filepath):
        os.makedirs(parent, exist_ok=True)


def _material_basename(raw_name: str) -> str:
    s = str(raw_name)
    return Path(s).stem if ("/" in s or "\\" in s or os.path.exists(s)) else s


def _is_vacuum_solvent(solvent_name: Optional[str]) -> bool:
    return (solvent_name or "vacuum").lower() in ("vacuum", "gas", "vapor", "none", "")


def _resolve_energy_engine(engine: Optional[str]) -> str:
    return "classical" if engine == "classical" else "egnn"


def _classify_load_error(err: Any) -> "PipelineStatus":
    msg = str(err).lower()
    return PipelineStatus.SKIPPED_THERMO if ("spinodal" in msg or "density" in msg) else PipelineStatus.FAILED_ERROR


def _format_cdft_summary(name: str, mat: Material, p_wall: float, gamma_ex: float, t_cdft: float) -> str:
    return (
        f"Material: {name}\nDimension Mode: {mat.dimension_mode}\nNum Sites: {mat.num_sites}\n"
        f"Temperature: {mat.temperature_k:.2f} K\nBulk Density: {mat.bulk_density_a3:.6f} Å^-3\n"
        f"Bulk Pressure: {mat.bulk_pressure_bar:.4f} bar\nChemical Potential: {mat.bulk_mu:.4f} k_B T\n"
        f"Wall Contact Pressure: {p_wall:.4f} bar\nExcess Adsorption: {gamma_ex:.6f} Å^-2\n"
        f"cDFT Solver Runtime: {t_cdft:.3f} s\n"
    )


def _cdft_fields(
    mat: Material, p_wall: float, contact_ratio: float, gamma_ex: float, cdft_loss: float, t_cdft: float
) -> Dict[str, Any]:
    return {
        "cdft_runtime_seconds": t_cdft,
        "num_sites": mat.num_sites,
        "temperature_k": mat.temperature_k,
        "bulk_density_a3": mat.bulk_density_a3,
        "chemical_potential_kbt": mat.bulk_mu,
        "bulk_pressure_bar": mat.bulk_pressure_bar,
        "wall_pressure_bar": p_wall,
        "contact_ratio": contact_ratio,
        "excess_adsorption_a2": gamma_ex,
        "cdft_final_loss": cdft_loss,
    }


def get_global_egnn_model() -> Any:
    """Returns a module-level cached singleton EGNNForceField instance."""
    global _GLOBAL_EGNN_MODEL
    with _GLOBAL_CACHE_LOCK:
        if _GLOBAL_EGNN_MODEL is None:
            from dens_city.boltzmann.egnn import EGNNForceField

            _GLOBAL_EGNN_MODEL = EGNNForceField(load_default_weights=True)
        return _GLOBAL_EGNN_MODEL


def get_global_gb_solver(dielectric_constant: float) -> Any:
    """Returns a module-level cached singleton GeneralizedBornSolvation instance."""
    with _GLOBAL_CACHE_LOCK:
        if dielectric_constant not in _GLOBAL_GB_SOLVERS:
            from dens_city.cdft.generalized_born import GeneralizedBornSolvation

            _GLOBAL_GB_SOLVERS[dielectric_constant] = GeneralizedBornSolvation(dielectric_constant=dielectric_constant)
        return _GLOBAL_GB_SOLVERS[dielectric_constant]


def get_or_create_flow_generator(energy_fn: Any, batch_size: int, n_atoms: int = 128) -> Any:
    """Returns a module-level cached singleton BoltzmannGenerator instance, reusing compiled JIT schedules."""
    global _GLOBAL_FLOW_GENERATOR
    expected_dim = 1 << ((n_atoms * 3 - 1).bit_length()) if n_atoms * 3 > 0 else 384
    with _GLOBAL_CACHE_LOCK:
        if (
            _GLOBAL_FLOW_GENERATOR is not None
            and getattr(_GLOBAL_FLOW_GENERATOR, "batch_size", None) == batch_size
            and getattr(_GLOBAL_FLOW_GENERATOR, "dim", None) in (expected_dim, n_atoms * 3)
        ):
            _GLOBAL_FLOW_GENERATOR.reset_parameters(energy_fn=energy_fn)
            return _GLOBAL_FLOW_GENERATOR
        _GLOBAL_FLOW_GENERATOR = BoltzmannGenerator(
            flow=Base2CartesianFlow(n_atoms=n_atoms, n_layers=4, hidden_dim=64),
            energy_fn=energy_fn,
            prior=None,
            batch_size=batch_size,
        )
        _GLOBAL_FLOW_GENERATOR.reset_parameters(energy_fn=energy_fn)
        return _GLOBAL_FLOW_GENERATOR


def generate_conformer_rotamer_diversity(
    coords: np.ndarray,
    atomic_numbers: List[int],
    bonds: List[Tuple[int, int, Any]],
    n_rot: int,
    n_conf: int,
    seed: int = 42,
) -> np.ndarray:
    """Generates (n_conf, N, 3) rigid-rotor conformers via exact Rodrigues rotations preserving bond lengths."""
    n_real = coords.shape[0]
    conf_array = np.zeros((n_conf, n_real, 3), dtype=np.float32)
    conf_array[0] = coords
    rng, z_arr = np.random.default_rng(seed), np.array(atomic_numbers[:n_real], dtype=np.int32)
    adj, valid_bonds = _build_adjacency(n_real, bonds or ())

    oh_pairs: List[Tuple[int, int, int]] = []
    for a1, a2, _ in valid_bonds:
        if {int(z_arr[a1]), int(z_arr[a2])} == {1, 8}:
            o_idx, h_idx = (a1, a2) if z_arr[a1] == 8 else (a2, a1)
            if (c_idx := next((n for n in adj[o_idx] if n != h_idx and z_arr[n] == 6), None)) is not None:
                dists = np.linalg.norm(coords - coords[h_idx], axis=-1)
                if any(
                    acc not in (o_idx, h_idx) and z_arr[acc] in (7, 8) and dists[acc] < 2.6 for acc in range(n_real)
                ):
                    oh_pairs.append((c_idx, o_idx, h_idx))

    open_created = False
    if oh_pairs and n_conf > 1:
        c_idx, o_idx, h_idx = oh_pairs[0]
        if (norm := float(np.linalg.norm(axis := coords[o_idx] - coords[c_idx]))) > 1e-4:
            u, v = axis / norm, coords[h_idx] - coords[o_idx]
            conf_array[1] = coords.copy()
            conf_array[1, h_idx] = coords[o_idx] + (-v + 2.0 * u * np.dot(u, v))
            open_created = True

    def subtree(root: int, parent: int) -> set[int]:
        visited, stack = set(), [root]
        while stack:
            visited.add(curr := stack.pop())
            stack.extend(nbr for nbr in adj[curr] if nbr != parent and nbr not in visited)
        return visited

    rot_bonds = [
        (a1, a2, np.array(list(sub), dtype=np.int32))
        for a1, a2, bt in valid_bonds
        if str(bt).strip() in ("1", "1.0")
        for sub in (subtree(a2, a1),)
        if a1 not in sub and 1 < len(sub) < (n_real - 1)
    ]
    staggered = np.array([-np.pi * 2 / 3, -np.pi / 3, np.pi / 3, np.pi * 2 / 3, np.pi], dtype=np.float32)

    for k in range(2 if open_created else 1, n_conf):
        if not rot_bonds:
            conf_array[k] = conf_array[1].copy() if (open_created and k < 4) else coords.copy()
            continue
        cur = coords.copy()
        chosen = (
            rot_bonds
            if (n_rot >= 10 and k >= n_conf // 2)
            else [
                rot_bonds[idx]
                for idx in rng.choice(
                    len(rot_bonds),
                    size=min(len(rot_bonds), max(1, int(rng.integers(1, min(5, len(rot_bonds) + 1))))),
                    replace=False,
                )
            ]
        )
        for a1, a2, sub_idx in chosen:
            if (norm := float(np.linalg.norm(axis := cur[a2] - cur[a1]))) < 1e-6:
                continue
            u, p0, sub_set = axis / norm, cur[a2], set(sub_idx.tolist())
            downstream = [nbr for nbr in adj[a2] if nbr in sub_set]
            if (
                downstream
                and (dn := float(np.linalg.norm(cur[downstream[0]] - p0))) > 1e-4
                and float(np.linalg.norm(np.cross(u, (cur[downstream[0]] - p0) / dn))) < 0.15
            ):
                perp = (
                    np.array([0.0, 1.0, 0.0], np.float32) if abs(u[1]) < 0.8 else np.array([0.0, 0.0, 1.0], np.float32)
                )
                n_vec = perp - np.dot(perp, u) * u
                rot_axis, theta = n_vec / max(1e-6, float(np.linalg.norm(n_vec))), float(rng.choice([1.23, -1.23]))
            else:
                rot_axis, theta = u, float(rng.choice(staggered)) + float(rng.normal(0.0, 0.08))
            r = cur[sub_idx] - p0
            cur[sub_idx] = (
                p0
                + r * np.cos(theta)
                + np.cross(rot_axis, r) * np.sin(theta)
                + rot_axis * np.sum(r * rot_axis, axis=-1, keepdims=True) * (1.0 - np.cos(theta))
            )
        conf_array[k] = cur.astype(np.float32)
    return conf_array


def _extract_bond_pairs(
    coords0: np.ndarray, bonds: Any, n_real: int
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    valid = [(int(b[0]), int(b[1])) for b in (bonds or ()) if int(b[0]) < n_real and int(b[1]) < n_real]
    if not valid:
        return None, None
    b_arr = np.array(valid, dtype=np.int32)
    return b_arr, np.linalg.norm(coords0[b_arr[:, 0]] - coords0[b_arr[:, 1]], axis=-1)


def _nonbonded_distances(xk: np.ndarray, b_arr: Optional[np.ndarray]) -> np.ndarray:
    dist = np.sqrt(np.sum((xk[:, None, :] - xk[None, :, :]) ** 2, axis=-1) + 1e-8)
    np.fill_diagonal(dist, 10.0)
    if b_arr is not None:
        dist[b_arr[:, 0], b_arr[:, 1]] = dist[b_arr[:, 1], b_arr[:, 0]] = 10.0
    return dist


def compute_conformer_internal_energy_diffs(coords_ens: np.ndarray, mat: Material) -> np.ndarray:
    """Computes intramolecular ΔE_k = E(x_k) - E(x_0) (kcal/mol) with stretch and steric clash penalties."""
    s_conf, n_real = coords_ens.shape[0], min(mat.num_sites, coords_ens.shape[1])
    delta_e = np.zeros(s_conf, dtype=np.float32)
    if s_conf <= 1 or n_real <= 1:
        return delta_e
    b_arr, d0 = _extract_bond_pairs(coords_ens[0, :n_real], getattr(mat, "bonds", []), n_real)
    for k in range(1, s_conf):
        xk, e_k, max_dev = coords_ens[k, :n_real], 0.0, 0.0
        if b_arr is not None and d0 is not None:
            dev = np.abs(np.linalg.norm(xk[b_arr[:, 0]] - xk[b_arr[:, 1]], axis=-1) - d0)
            max_dev = float(np.max(dev))
            e_k += float(250.0 * np.sum(dev**2))
        dist = _nonbonded_distances(xk, b_arr)
        e_k += float(np.sum(np.maximum(0.0, 1.10 - dist) ** 2) * 100.0)
        delta_e[k] = 10000.0 if (max_dev > 0.35 or float(np.min(dist)) < 0.85) else max(0.0, e_k)
    return delta_e


def _extract_atom_counts(z_list: List[int]) -> np.ndarray:
    """Count [heavy, O, N, halogen] atoms purely from atomic numbers."""
    n_heavy = sum(1 for z in z_list if z > 1)
    n_o = sum(1 for z in z_list if z == 8)
    n_n = sum(1 for z in z_list if z == 7)
    n_hal = sum(1 for z in z_list if z in (9, 17, 35, 53))
    return np.array([float(n_heavy), float(n_o), float(n_n), float(n_hal)], dtype=np.float32)


def _get_or_warm_solute_conformers(mat: Material, s_fixed: int = 16) -> Tuple[Any, ...]:
    """Thread-safe lookup/generation of deterministic rotamer ensemble and descriptors for a solute."""
    n_sites_real, n_rot = mat.num_sites, getattr(mat, "num_rotatable_bonds", 0)
    z_list = [getattr(s, "atomic_number", 6) for s in mat.sites] if mat.sites else [6] * max(1, n_sites_real)
    solute_key = (
        mat.name,
        n_sites_real,
        n_rot,
        tuple(z_list),
        round(float(getattr(mat, "effective_sigma", 0.0)), 6),
        round(float(getattr(mat, "effective_epsilon_k", 0.0)), 6),
    )
    with _GLOBAL_CACHE_LOCK:
        cached = _GLOBAL_SOLUTE_CONFORMER_CACHE.get(solute_key)
    if cached is not None:
        return cached[0].copy(), cached[1].copy(), *cached[2:]

    x_ground = (
        np.array([[s.x, s.y, s.z] for s in mat.sites], dtype=np.float32)
        if mat.sites
        else np.zeros((max(1, n_sites_real), 3), dtype=np.float32)
    )
    bonds = getattr(mat, "bonds", [])
    div_conf = generate_conformer_rotamer_diversity(x_ground, z_list, bonds, n_rot=n_rot, n_conf=s_fixed, seed=42)
    delta_e = compute_conformer_internal_energy_diffs(div_conf[:, :n_sites_real], mat)
    bq_list = mat.base_charges or mat.compute_topological_base_charges(kappa=0.10, q_max=0.50)
    atom_counts = _extract_atom_counts(z_list)
    entry = (div_conf.copy(), delta_e.copy(), bq_list, z_list, atom_counts, x_ground, bonds)
    with _GLOBAL_CACHE_LOCK:
        _GLOBAL_SOLUTE_CONFORMER_CACHE[solute_key] = entry
    return div_conf, delta_e, bq_list, z_list, atom_counts, x_ground, bonds


def clean_device_memory() -> None:
    """Host-side GC, parameter gradient detachment, and device allocator cache flushing."""
    clear_param_grads(_GLOBAL_EGNN_MODEL)
    gc.collect()
    try:
        from tinygrad.device import Device

        dev = Device[Device.DEFAULT]
        dev.synchronize()
        if (allocator := getattr(dev, "allocator", None)) is not None and hasattr(allocator, "free_cache"):
            allocator.free_cache()
    except Exception:
        pass


class PipelineStatus(str, Enum):
    SUCCESS = "SUCCESS"
    SUCCESS_CDFT_ONLY = "SUCCESS_CDFT_ONLY"
    SKIPPED_THERMO = "SKIPPED_THERMO"
    FAILED_TRAINING = "FAILED_TRAINING"
    FAILED_TIMEOUT = "FAILED_TIMEOUT"
    FAILED_ERROR = "FAILED_ERROR"


@dataclass
class MaterialPipelineTask:
    """Specification of a single material processing task in the batch pipeline."""

    material_path_or_name: str
    out_dir: str
    temperature_k: float = 300.0
    pressure_bar: Optional[float] = 1.0
    chemical_potential_kbt: Optional[float] = None
    bulk_density_a3: Optional[float] = None
    slit_width_a: Optional[float] = None
    grid: int = 128
    cdft_steps: int = 60
    cdft_lr: float = 0.02
    bg_steps: int = 40
    bg_batch_size: int = 512
    bg_lr: float = 0.01
    bg_samples: int = 100
    bg_w_tor: float = 0.0
    bg_mcmc_steps: int = 0
    bg_mcmc_step_size: float = 0.1
    skip_bg: bool = False
    debug: bool = False
    debug_log_path: Optional[str] = None
    r_cut: Optional[float] = None
    energy_engine: str = "classical"
    material_obj: Optional[Material] = None
    solvent_name: str = "vacuum"
    dielectric_constant: Optional[float] = None
    formal_charge: Optional[float] = None
    solute_id: Optional[str] = None
    solute_name: Optional[str] = None
    save_artifacts: bool = True
    eval_loocv: bool = False


@dataclass
class MaterialPipelineResult:
    """Structured outcome and physical observables from a pipeline execution."""

    material_name: str
    status: str
    solute_id: Optional[str] = None
    solute_name: Optional[str] = None
    error_message: Optional[str] = None
    runtime_seconds: float = 0.0
    cdft_runtime_seconds: float = 0.0
    bg_runtime_seconds: float = 0.0
    num_sites: int = 0
    temperature_k: float = 0.0
    bulk_density_a3: float = 0.0
    chemical_potential_kbt: float = 0.0
    bulk_pressure_bar: float = 0.0
    wall_pressure_bar: float = 0.0
    contact_ratio: float = 1.0
    excess_adsorption_a2: float = 0.0
    cdft_final_loss: float = 0.0
    bg_final_loss: Optional[float] = None
    bg_log_likelihood: Optional[float] = None
    bg_energy_mean: Optional[float] = None
    bg_energy_var: Optional[float] = None
    solvation_free_energy_kcal_mol: Optional[float] = None
    born_solvation_kcal_mol: Optional[float] = None
    quantum_charges: Optional[List[float]] = None
    solvent_name: Optional[str] = None
    solvent_dielectric: Optional[float] = None
    egnn_energy: Optional[float] = None
    egnn_force_rms: Optional[float] = None
    krr_residual_kcal_mol: Optional[float] = None
    krr_loocv_residual_kcal_mol: Optional[float] = None
    krr_epistemic_density: Optional[float] = None
    artifact_dir: Optional[str] = None
    artifacts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MaterialPipelineResult":
        valid_fields = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid_fields})


def write_xyz_trajectory(
    filepath: str,
    coords: np.ndarray,
    site_names: List[str],
    energies: Optional[List[float]] = None,
    material_name: str = "",
) -> None:
    """Writes a multi-frame atomic trajectory in standard XYZ format."""
    B, N, _ = coords.shape
    _safe_makedirs_for_file(filepath)
    elems = [
        "".join(c for c in (site_names[a] if a < len(site_names) else "X") if c.isalpha())
        or (site_names[a] if a < len(site_names) else "X")
        for a in range(N)
    ]
    lines: List[str] = []
    for frame_idx in range(B):
        e_str = (
            f" | Energy: {energies[frame_idx]:.4f} K" if (energies is not None and frame_idx < len(energies)) else ""
        )
        lines.extend((str(N), f"Frame {frame_idx} | Material: {material_name}{e_str}"))
        lines.extend(
            f"{elems[a]:<4} {coords[frame_idx, a, 0]:12.6f} {coords[frame_idx, a, 1]:12.6f} {coords[frame_idx, a, 2]:12.6f}"
            for a in range(N)
        )
    atomic_write_text(filepath, "\n".join(lines) + "\n")


def save_flow_weights(filepath: str, flow: Any) -> None:
    """Serializes trainable weights from RealNVPFlow or CompositeFlow to an NPZ archive."""
    _safe_makedirs_for_file(filepath)
    atomic_save_npz(filepath, {k: v.numpy() for k, v in nn.state.get_state_dict(flow).items()})


def _run_single_material_bg(
    task: MaterialPipelineTask,
    material: Material,
    rho_profile: np.ndarray,
    slit_w: float,
    mat_out_dir: str,
    artifacts: List[str],
) -> Tuple[float, float, List[float]]:
    t_bg_0 = time.perf_counter()
    n_sites, box_size_3d = material.num_sites, (30.0, 30.0, slit_w)
    energy_fn: Any = (
        EGNNMicroscopicEnergy(material=material, box_size=box_size_3d)
        if _resolve_energy_engine(task.energy_engine) == "egnn"
        else MicroscopicEnergy(
            material=material, box_size=box_size_3d, r_cut=task.r_cut, pad_to_128=True, target_n_particles=128
        )
    )
    n_pad = energy_fn.n_particles
    flow = Base2CartesianFlow(n_atoms=n_pad, n_layers=4, hidden_dim=64)
    prior = CDFTBaseDistribution(rho_z=rho_profile, l_z=slit_w, box_size_xy=(30.0, 30.0), n_particles=n_pad)
    generator = BoltzmannGenerator(
        flow=flow,
        energy_fn=energy_fn,
        prior=prior,
        temperature_k=material.temperature_k,
        learning_rate=task.bg_lr,
        batch_size=task.bg_batch_size,
        w_torsion=task.bg_w_tor,
        dihedral_quadruplets=material.dihedral_quadruplets,
    )
    bg_losses = generator.train(steps=task.bg_steps, batch_size=task.bg_batch_size, verbose=False)
    if not np.all(np.isfinite(bg_losses)):
        raise ValueError(f"Non-finite loss detected during Boltzmann flow training: {bg_losses}")
    bg_loss = bg_losses[-1] if bg_losses else 0.0

    all_samples, all_energies = [], []
    for _ in range(math.ceil(task.bg_samples / task.bg_batch_size)):
        b_pad = generator.sample(
            n_samples=task.bg_batch_size,
            return_all_pad=True,
            mcmc_steps=task.bg_mcmc_steps,
            mcmc_step_size=task.bg_mcmc_step_size,
        )
        b_eng = energy_fn.eval_energy(b_pad)
        b_real = b_pad[:, :n_sites, :] if len(b_pad.shape) == 3 else b_pad[:n_sites, :]
        Tensor.realize(b_real, b_eng)
        all_samples.append(b_real.numpy())
        all_energies.extend(b_eng.numpy().tolist())

    samples_np = np.concatenate(all_samples, axis=0)[: task.bg_samples]
    energies = all_energies[: task.bg_samples]
    if len(samples_np.shape) == 2:
        samples_np = samples_np.reshape(task.bg_samples, n_sites, 3)
    t_bg = time.perf_counter() - t_bg_0

    site_names = [s.site_name for s in material.sites] if material.sites else [material.name]
    xyz_path, weights_path = os.path.join(mat_out_dir, "trajectory.xyz"), os.path.join(mat_out_dir, "flow_weights.npz")
    write_xyz_trajectory(xyz_path, samples_np, site_names, energies, material.name)
    save_flow_weights(weights_path, flow)
    artifacts.extend([xyz_path, weights_path])
    return bg_loss, t_bg, energies


def process_material_task(task: MaterialPipelineTask) -> MaterialPipelineResult:
    """Executes the complete single-material pipeline with structured exception handling."""
    t_start = time.perf_counter()
    mat_basename = _material_basename(task.material_path_or_name)
    mat_out_dir = os.path.join(task.out_dir, mat_basename)
    os.makedirs(mat_out_dir, exist_ok=True)
    artifacts: List[str] = []

    try:
        material = MaterialLoader.load_material(
            material_name_or_path=task.material_path_or_name,
            temperature_k=task.temperature_k,
            bulk_density_a3=task.bulk_density_a3,
            pressure_bar=task.pressure_bar,
            chemical_potential_kbt=task.chemical_potential_kbt,
        )
    except Exception as e:
        return MaterialPipelineResult(
            material_name=mat_basename,
            status=_classify_load_error(e).value,
            error_message=f"Thermodynamic routing failed: {e}",
            runtime_seconds=time.perf_counter() - t_start,
            artifact_dir=mat_out_dir,
        )

    t_cdft_0 = time.perf_counter()
    try:
        slit_w = task.slit_width_a if task.slit_width_a is not None else max(40.0, 12.0 * material.effective_sigma)
        cdft = TinyCDFT(
            material=material,
            n_grid=task.grid,
            slit_width_a=slit_w,
            temperature_k=material.temperature_k,
            bulk_density_a3=material.bulk_density_a3,
            learning_rate=task.cdft_lr,
        )
        cdft_res = cdft.solve(steps=task.cdft_steps, verbose=False)
        t_cdft = time.perf_counter() - t_cdft_0
        rho_profile = cdft.get_density_profile()
        p_wall, contact_ratio, gamma_ex = (
            cdft.get_wall_contact_pressure(),
            cdft.get_contact_ratio(),
            cdft.get_excess_adsorption(),
        )
        cdft_loss = (
            cdft_res.get("final_loss", 0.0) if isinstance(cdft_res, dict) else (cdft_res[-1] if cdft_res else 0.0)
        )

        npy_path, csv_path, summary_path = (
            os.path.join(mat_out_dir, "density_profile.npy"),
            os.path.join(mat_out_dir, "density_profile.csv"),
            os.path.join(mat_out_dir, "cdft_summary.txt"),
        )
        atomic_save_npy(npy_path, rho_profile)
        z_grid = np.linspace(0.5 * cdft.dz_val, cdft.slit_width_a - 0.5 * cdft.dz_val, cdft.n_grid)
        csv_buf = io.StringIO()
        np.savetxt(
            csv_buf, np.column_stack([z_grid, rho_profile]), delimiter=",", header="z_angstrom,rho_a3", comments=""
        )
        atomic_write_text(csv_path, csv_buf.getvalue())
        atomic_write_text(summary_path, _format_cdft_summary(material.name, material, p_wall, gamma_ex, t_cdft))
        artifacts.extend([npy_path, csv_path, summary_path])
    except Exception as e:
        return MaterialPipelineResult(
            material_name=mat_basename,
            status=PipelineStatus.FAILED_ERROR.value,
            error_message=f"cDFT screening failed: {e}\n{traceback.format_exc()}",
            runtime_seconds=time.perf_counter() - t_start,
            num_sites=material.num_sites,
            temperature_k=material.temperature_k,
            bulk_density_a3=material.bulk_density_a3,
            chemical_potential_kbt=material.bulk_mu,
            bulk_pressure_bar=material.bulk_pressure_bar,
            artifact_dir=mat_out_dir,
            artifacts=artifacts,
        )

    cdft_kw = _cdft_fields(material, p_wall, contact_ratio, gamma_ex, cdft_loss, t_cdft)
    s_name_val = getattr(task, "solvent_name", "vacuum") or "vacuum"
    is_vac = _is_vacuum_solvent(s_name_val)
    solv_kw = {
        "solvation_free_energy_kcal_mol": 0.0 if is_vac else None,
        "born_solvation_kcal_mol": 0.0 if is_vac else None,
        "solvent_name": s_name_val,
        "solvent_dielectric": 1.0 if is_vac else getattr(task, "dielectric_constant", None),
    }
    if task.skip_bg:
        return MaterialPipelineResult(
            material_name=mat_basename,
            status=PipelineStatus.SUCCESS_CDFT_ONLY.value,
            runtime_seconds=time.perf_counter() - t_start,
            artifact_dir=mat_out_dir,
            artifacts=artifacts,
            **cdft_kw,
            **solv_kw,
        )

    try:
        bg_loss, t_bg, energies = _run_single_material_bg(task, material, rho_profile, slit_w, mat_out_dir, artifacts)
    except Exception as e:
        return MaterialPipelineResult(
            material_name=mat_basename,
            status=PipelineStatus.FAILED_TRAINING.value,
            error_message=f"Boltzmann Generator training failed: {e}\n{traceback.format_exc()}",
            runtime_seconds=time.perf_counter() - t_start,
            artifact_dir=mat_out_dir,
            artifacts=artifacts,
            **cdft_kw,
        )

    return MaterialPipelineResult(
        material_name=mat_basename,
        status=PipelineStatus.SUCCESS.value,
        runtime_seconds=time.perf_counter() - t_start,
        bg_runtime_seconds=t_bg,
        bg_final_loss=bg_loss,
        bg_energy_mean=float(np.mean(energies)) if energies else None,
        bg_energy_var=float(np.var(energies)) if energies else None,
        artifact_dir=mat_out_dir,
        artifacts=artifacts,
        **cdft_kw,
        **solv_kw,
    )


class AsyncArtifactWriter:
    """Background asynchronous worker thread for non-blocking disk I/O."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled, self.q, self._lock, self._closed = enabled, queue.Queue(), threading.Lock(), False
        self._thread = threading.Thread(target=self._worker, daemon=True) if enabled else None
        if self._thread is not None:
            self._thread.start()

    def _enqueue(self, item: Tuple[str, str, Any]) -> None:
        with self._lock:
            if not self.enabled:
                return
            if self._closed or self._thread is None:
                _logger.warning("AsyncArtifactWriter ignored %s write to %s after close", item[0], item[1])
                return
            self.q.put(item)

    def _worker(self) -> None:
        while (item := self.q.get()) is not None:
            action, path, payload = item
            try:
                _safe_makedirs_for_file(path)
                if action == "npy":
                    atomic_save_npy(path, payload)
                elif action == "csv":
                    csv_buf = io.StringIO()
                    np.savetxt(csv_buf, payload[1], delimiter=",", header=payload[0], comments="")
                    atomic_write_text(path, csv_buf.getvalue())
                elif action == "txt":
                    atomic_write_text(path, payload)
                elif action == "xyz":
                    write_xyz_trajectory(path, *payload)
                elif action == "npz":
                    atomic_save_npz(path, payload)
            except Exception as exc:
                _logger.warning("AsyncArtifactWriter failed for %s (%s): %s", action, path, exc)
            finally:
                self.q.task_done()
        self.q.task_done()

    def write_npy(self, path: str, arr: np.ndarray) -> None:
        self._enqueue(("npy", path, arr))

    def write_csv(self, path: str, header: str, data: np.ndarray) -> None:
        self._enqueue(("csv", path, (header, data)))

    def write_txt(self, path: str, text: str) -> None:
        self._enqueue(("txt", path, text))

    def write_xyz(
        self,
        path: str,
        coords: np.ndarray,
        site_names: List[str],
        energies: Optional[List[float]] = None,
        material_name: str = "",
    ) -> None:
        self._enqueue(("xyz", path, (coords, site_names, energies, material_name)))

    def write_npz(self, path: str, np_dict: Dict[str, np.ndarray]) -> None:
        self._enqueue(("npz", path, np_dict))

    def flush(self) -> None:
        with self._lock:
            if not self.enabled or self._closed or self._thread is None:
                return
        self.q.join()

    def close(self) -> None:
        with self._lock:
            if not self.enabled or self._closed or self._thread is None:
                return
            self._closed, worker, self._thread = True, self._thread, None
            self.q.put(None)
        worker.join()


def _load_single_material_worker_unpack(args: Tuple) -> Tuple[int, Optional[Material], Optional[str]]:
    """Worker entrypoint for ProcessPool material loading and FMT/WCA kernel precomputation."""
    task_idx, mat_path_or_name, temp_k, density, p_bar, mu_kbt = args
    try:
        mat = MaterialLoader.load_material(
            material_name_or_path=mat_path_or_name,
            temperature_k=temp_k,
            bulk_density_a3=density,
            pressure_bar=p_bar,
            chemical_potential_kbt=mu_kbt,
        )
        n_grid, slit_w = 128, max(40.0, 12.0 * mat.effective_sigma)
        dz = slit_w / n_grid
        fmt = KernelBuilder.build_fmt_planar_kernels_np(mat.effective_sigma, dz)
        att_arr, _ = KernelBuilder.build_wca_attraction_kernel_np(mat.effective_sigma, mat.effective_epsilon_k, dz)
        v_ext = (
            KernelBuilder.build_slit_wall_potential_np(
                n_grid=n_grid, dz=dz, fluid_sigma=mat.effective_sigma, wall_sigma=3.4, wall_epsilon_k=50.0
            )
            / mat.temperature_k
        )
        mat.precomputed_cdft_data = {
            **{f"fmt_{k}": fmt[k] for k in ("w3", "w2", "w1", "w0", "wv2", "wv1")},
            "att_arr": att_arr,
            "v_ext_np": v_ext,
            "slit_w": slit_w,
            "dz": dz,
        }
        return task_idx, mat, None
    except Exception as e:
        return task_idx, None, str(e)


@dataclass
class PreparedMolecularBatch:
    """Device-ready batch with pre-parsed materials and metadata."""

    tasks: List[MaterialPipelineTask]
    batch_size: int
    loaded_materials: List[Material]
    task_indices: List[int]
    results_map: Dict[int, MaterialPipelineResult]
    mol_batch: Optional[MolecularBatch] = None
    batched_cdft: Optional[BatchedTinyCDFT] = None
    energy_fn: Optional[MicroscopicEnergy] = None
    t_assembly_start: float = field(default_factory=time.perf_counter)
    eval_loocv: bool = False
    energy_engine: Optional[str] = None


def _collect_loaded_batch(
    chunk: List[MaterialPipelineTask],
    load_results: List[Tuple[int, Optional[Material], Optional[str]]],
    t_start: float,
    batch_size: int,
    default_save_artifacts: bool,
    energy_engine: Optional[str] = None,
) -> PreparedMolecularBatch:
    results_map: Dict[int, MaterialPipelineResult] = {}
    loaded_materials: List[Material] = []
    task_indices: List[int] = []
    for idx, mat, err in load_results:
        task = chunk[idx]
        m_name = _material_basename(task.material_path_or_name or (mat.name if mat else f"mat_{idx}"))
        mat_dir = os.path.join(task.out_dir, m_name)
        if getattr(task, "save_artifacts", default_save_artifacts):
            os.makedirs(mat_dir, exist_ok=True)
        if mat is not None:
            loaded_materials.append(mat)
            task_indices.append(idx)
        else:
            results_map[idx] = MaterialPipelineResult(
                material_name=m_name,
                status=_classify_load_error(err).value,
                error_message=f"Thermodynamic routing failed: {err}",
                runtime_seconds=time.perf_counter() - t_start,
                artifact_dir=mat_dir,
            )
    return PreparedMolecularBatch(
        tasks=chunk,
        batch_size=batch_size,
        loaded_materials=loaded_materials,
        task_indices=task_indices,
        results_map=results_map,
        t_assembly_start=t_start,
        eval_loocv=any(getattr(t, "eval_loocv", False) for t in chunk),
        energy_engine=energy_engine,
    )


class AsyncBatchPrefetcher:
    """Double-buffered background batch loader and prefetcher."""

    def __init__(
        self,
        task_chunks: List[List[MaterialPipelineTask]],
        batch_size: int = 512,
        max_workers: Optional[int] = None,
        prefetch_depth: int = 2,
        energy_engine: str = "classical",
    ):
        self.task_chunks, self.batch_size = task_chunks, batch_size
        self.max_workers = max_workers or min(32, os.cpu_count() or 4)
        self.energy_engine = energy_engine
        self.queue: queue.Queue = queue.Queue(maxsize=prefetch_depth)
        self._lock = threading.Lock()
        self._shutdown_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "AsyncBatchPrefetcher":
        with self._lock:
            if self._shutdown_event.is_set():
                raise RuntimeError("Cannot start a closed AsyncBatchPrefetcher")
            if self._thread is not None and self._thread.is_alive():
                return self
            self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="AsyncBatchPrefetcher")
            self._thread.start()
        return self

    def _put_with_shutdown(self, item: Any) -> None:
        while not self._shutdown_event.is_set():
            try:
                self.queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _worker_loop(self) -> None:
        try:
            mp_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=self.max_workers, mp_context=mp_ctx) as executor:
                for chunk in self.task_chunks:
                    if self._shutdown_event.is_set():
                        break
                    self._put_with_shutdown(self._assemble_batch(chunk, executor))
        except Exception:
            traceback.print_exc()
        finally:
            self._put_with_shutdown(None)

    def _assemble_batch(
        self, chunk: List[MaterialPipelineTask], executor: ProcessPoolExecutor
    ) -> PreparedMolecularBatch:
        t_start = time.perf_counter()
        worker_args = [
            (i, t.material_path_or_name, t.temperature_k, t.bulk_density_a3, t.pressure_bar, t.chemical_potential_kbt)
            for i, t in enumerate(chunk)
            if t.material_obj is None
        ]
        results: List[Tuple[int, Optional[Material], Optional[str]]] = [
            (i, t.material_obj, None) for i, t in enumerate(chunk) if t.material_obj is not None
        ]
        if worker_args:
            results.extend(executor.map(_load_single_material_worker_unpack, worker_args))
        prepared = _collect_loaded_batch(
            chunk,
            results,
            t_start,
            self.batch_size,
            default_save_artifacts=False,
            energy_engine=self.energy_engine,
        )
        for mat in prepared.loaded_materials:
            _get_or_warm_solute_conformers(mat, s_fixed=16)
        return prepared

    def __iter__(self):
        return self

    def __next__(self) -> PreparedMolecularBatch:
        while True:
            if self._shutdown_event.is_set() or (self._thread is None and self.queue.empty()):
                raise StopIteration
            try:
                item = self.queue.get(timeout=0.1)
            except queue.Empty:
                if self._shutdown_event.is_set() or self._thread is None or not self._thread.is_alive():
                    raise StopIteration
                continue
            if item is None or self._shutdown_event.is_set():
                raise StopIteration
            return item

    def close(self) -> None:
        self._shutdown_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)


@dataclass
class _ReadoutInputs:
    x: np.ndarray
    z: np.ndarray
    bq: np.ndarray
    mask: np.ndarray
    mol_mask: np.ndarray
    delta_e: np.ndarray
    dielectric: np.ndarray
    hbond: np.ndarray
    s_vec: np.ndarray
    atom_counts: np.ndarray
    vdw_solv: np.ndarray
    dg_self_assoc: np.ndarray
    formal_charge: np.ndarray
    is_vacuum: np.ndarray
    temp_k: float
    solvent_names: List[str] = field(default_factory=list)
    input_charges: np.ndarray = field(default_factory=lambda: np.zeros((0, 128), dtype=np.float32))
    has_input_charges: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))


@dataclass
class _GpuReadouts:
    total_solv: np.ndarray
    gb_mean: np.ndarray
    q_mean: np.ndarray
    u_egnn: np.ndarray
    f_egnn: np.ndarray


def _prepare_batch_solvers(prepared_batch: PreparedMolecularBatch) -> Tuple[MolecularBatch, BatchedTinyCDFT, Any]:
    from dens_city.boltzmann.energy import get_or_create_egnn_energy, get_or_create_microscopic_energy
    from dens_city.cdft.cdft import get_or_create_batched_cdft

    bs, tasks = prepared_batch.batch_size, prepared_batch.tasks
    mol_batch = prepared_batch.mol_batch or MolecularBatch.create_batch(
        materials=prepared_batch.loaded_materials, batch_size=bs, target_n_particles=128
    )
    batched_cdft = prepared_batch.batched_cdft or get_or_create_batched_cdft(
        batch=mol_batch, batch_size=bs, n_grid=128, learning_rate=tasks[0].cdft_lr if tasks else 0.02
    )
    task_engine = _resolve_energy_engine(tasks[0].energy_engine if tasks else None)
    pref_engine = _resolve_energy_engine(prepared_batch.energy_engine) if prepared_batch.energy_engine else None
    if task_engine == "egnn" or pref_engine == "egnn":
        energy_fn = (
            prepared_batch.energy_fn
            if isinstance(prepared_batch.energy_fn, EGNNMicroscopicEnergy)
            else get_or_create_egnn_energy(
                material=mol_batch, egnn_ff=get_global_egnn_model(), batch_size=bs, n_particles=128
            )
        )
    else:
        energy_fn = prepared_batch.energy_fn or get_or_create_microscopic_energy(material=mol_batch, pad_to_128=True)
    return mol_batch, batched_cdft, energy_fn


def _run_batched_cdft_stage(
    prepared_batch: PreparedMolecularBatch,
    batched_cdft: BatchedTinyCDFT,
    async_writer: Optional[AsyncArtifactWriter],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    t0 = time.perf_counter()
    losses = batched_cdft.solve(steps=prepared_batch.tasks[0].cdft_steps if prepared_batch.tasks else 50, verbose=False)
    t_cdft_per_mat = (time.perf_counter() - t0) / max(1, len(prepared_batch.loaded_materials))
    profiles, pressures, ratios, gammas = batched_cdft.get_observables()
    if async_writer and async_writer.enabled:
        for li, oi in enumerate(prepared_batch.task_indices):
            task = prepared_batch.tasks[oi]
            if not getattr(task, "save_artifacts", False):
                continue
            mat = prepared_batch.loaded_materials[li]
            m_name = _material_basename(getattr(task, "material_path_or_name", None) or mat.name)
            mat_dir = os.path.join(task.out_dir, m_name)
            dz, sw = batched_cdft.dz_vals[li], batched_cdft.slit_widths[li]
            z_grid = np.linspace(0.5 * dz, sw - 0.5 * dz, batched_cdft.n_grid)
            async_writer.write_npy(os.path.join(mat_dir, "density_profile.npy"), profiles[li])
            async_writer.write_csv(
                os.path.join(mat_dir, "density_profile.csv"),
                "z_angstrom,rho_a3",
                np.column_stack([z_grid, profiles[li]]),
            )
            async_writer.write_txt(
                os.path.join(mat_dir, "cdft_summary.txt"),
                _format_cdft_summary(m_name, mat, pressures[li], gammas[li], t_cdft_per_mat),
            )
    return profiles, pressures, ratios, gammas, (losses[-1] if losses else 0.0), t_cdft_per_mat


def _run_batched_boltzmann_stage(
    loaded_materials: List[Material],
    batch_tasks: List[MaterialPipelineTask],
    energy_fn: Any,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, Dict[str, np.ndarray]]:
    t0, n_loaded = time.perf_counter(), len(loaded_materials)
    bg_samples = batch_tasks[0].bg_samples if batch_tasks else 32
    mean_e, var_e, mean_log_pxs = (
        np.zeros(n_loaded, dtype=np.float32),
        np.zeros(n_loaded, dtype=np.float32),
        np.zeros(n_loaded, dtype=np.float32),
    )

    if all((m.num_sites <= 1 or m.dimension_mode == "1D_SPHERICAL") for m in loaded_materials):
        return (
            np.zeros((bg_samples, n_loaded, 128, 3), dtype=np.float32),
            mean_e,
            var_e,
            mean_log_pxs,
            0.0,
            time.perf_counter() - t0,
            {},
        )

    bg_steps_req = batch_tasks[0].bg_steps if batch_tasks else 30
    max_sites = max((m.num_sites for m in loaded_materials), default=1)
    cal_steps = min(bg_steps_req, 20 if max_sites <= 6 else (30 if max_sites <= 20 else bg_steps_req))
    min_steps = 10 if max_sites <= 6 else (15 if max_sites <= 20 else 20)

    generator = get_or_create_flow_generator(energy_fn=energy_fn, batch_size=batch_size, n_atoms=128)
    bg_losses = generator.train(
        steps=cal_steps, batch_size=batch_size, verbose=False, early_stopping=True, min_steps=min_steps, patience=3
    )
    t_bg = time.perf_counter() - t0
    stacked_samples = generator.sample_coords(n_samples=bg_samples)
    if stacked_samples.ndim == 4 and stacked_samples.shape[0] > 0 and stacked_samples.shape[1] == batch_size:
        eval_fn = getattr(energy_fn, "eval_energy", energy_fn)
        e_tensors = [
            eval_fn(Tensor(stacked_samples[i], dtype=dtypes.float32)) for i in range(min(4, stacked_samples.shape[0]))
        ]
        e_arr = Tensor.stack(*e_tensors, dim=0).numpy()[:, :n_loaded]
        mean_e, var_e = np.mean(e_arr, axis=0).astype(np.float32), np.var(e_arr, axis=0).astype(np.float32)

    np_weights = (
        {k: v.numpy() for k, v in nn.state.get_state_dict(generator.flow).items()}
        if any(getattr(t, "save_artifacts", False) for t in batch_tasks)
        else {}
    )
    clear_param_grads(_GLOBAL_EGNN_MODEL)
    return stacked_samples, mean_e, var_e, mean_log_pxs, (bg_losses[-1] if bg_losses else 0.0), t_bg, np_weights


def _inject_flow_conformers(
    div_conf: np.ndarray,
    delta_e: np.ndarray,
    mat: Material,
    mat_coords: Optional[np.ndarray],
    x_ground: np.ndarray,
    bonds: Any,
    s_fixed: int,
) -> np.ndarray:
    n_sites = mat.num_sites
    if mat_coords is None or len(mat_coords) == 0 or n_sites <= 1 or np.max(np.abs(mat_coords)) >= 50.0:
        return delta_e
    b_arr, d0 = _extract_bond_pairs(x_ground, bonds, n_sites)
    injected = False
    for k in range(min(s_fixed // 4, len(mat_coords))):
        xk = mat_coords[k, :n_sites]
        if (
            b_arr is not None
            and d0 is not None
            and float(np.max(np.abs(np.linalg.norm(xk[b_arr[:, 0]] - xk[b_arr[:, 1]], axis=-1) - d0))) > 0.35
        ) or float(np.min(_nonbonded_distances(xk, b_arr))) < 0.85:
            continue
        div_conf[s_fixed - 1 - k, :n_sites] = xk
        injected = True
    return compute_conformer_internal_energy_diffs(div_conf[:, :n_sites], mat) if injected else delta_e


def _resolve_solvent_and_pair_terms(
    mat: Material, task: MaterialPipelineTask, s_name: str, temp_k: float
) -> Tuple[float, np.ndarray, float, float, float]:
    from dens_city.utils.solvents import get_solvent_descriptors_vector, get_solvent_dielectric, get_solvent_properties
    from dens_city.utils.thermo import compute_neat_liquid_self_association_correction

    solv_key = (s_name.lower(), round(temp_k, 2))
    with _GLOBAL_CACHE_LOCK:
        solv_cached = _GLOBAL_SOLVENT_CACHE.get(solv_key)
    if solv_cached is None:
        p = get_solvent_properties(s_name)
        solv_cached = (
            get_solvent_dielectric(s_name, temp_k=temp_k),
            get_solvent_descriptors_vector(s_name),
            p.hbond_capacity,
            (np.pi / 6.0) * p.number_density_a3 * (p.kinetic_diameter_a**3),
            p.hbond_donor_moment,
            p.hbond_acceptor_moment,
            p.kinetic_diameter_a,
            p.number_density_a3,
            p.refractive_index,
            getattr(p, "smiles", None),
        )
        with _GLOBAL_CACHE_LOCK:
            _GLOBAL_SOLVENT_CACHE[solv_key] = solv_cached

    eps_cached, s_vec, hbond_cap, eta_solv, alpha_s, beta_s, solv_sig, solv_rho, refr_idx, solv_smi = solv_cached
    eps_solvent = (
        float(task.dielectric_constant) if getattr(task, "dielectric_constant", None) is not None else eps_cached
    )

    eff_solv_smiles = getattr(task, "solvent_smiles", None) or solv_smi or ""
    mat_z = tuple(getattr(s, "atomic_number", 6) for s in mat.sites)
    pair_key = (
        mat.name,
        mat_z,
        round(float(getattr(mat, "effective_sigma", 0.0)), 6),
        round(float(getattr(mat, "effective_epsilon_k", 0.0)), 6),
        s_name.lower(),
        round(temp_k, 2),
        eff_solv_smiles,
    )
    has_vdw_override = getattr(task, "vdw_energy", None) is not None
    with _GLOBAL_CACHE_LOCK:
        pair_cached = None if has_vdw_override else _GLOBAL_SOLVATION_PAIR_CACHE.get(pair_key)
    if pair_cached is not None:
        return eps_solvent, s_vec, hbond_cap, pair_cached[0], pair_cached[1]

    if has_vdw_override:
        vdw_solv = float(task.vdw_energy)  # type: ignore[attr-defined]
    else:
        try:
            vdw_solv = mat.compute_solvation_in_solvent(
                solvent_sigma=solv_sig, solvent_rho=solv_rho, refractive_index=refr_idx, temp_k=temp_k
            )
        except Exception:
            vdw_solv = float(getattr(mat, "solvation_free_energy_kcal_mol", 0.0))

    dg_self = compute_neat_liquid_self_association_correction(
        solute_name=mat.name,
        solvent_name=s_name,
        alpha_s=alpha_s,
        beta_s=beta_s,
        packing_fraction=float(eta_solv),
        temp_k=temp_k,
        solute=mat,
        solute_smiles=getattr(mat, "smiles", None),
        solvent_smiles=eff_solv_smiles or None,
    )
    if not has_vdw_override:
        with _GLOBAL_CACHE_LOCK:
            _GLOBAL_SOLVATION_PAIR_CACHE[pair_key] = (vdw_solv, dg_self)
    return eps_solvent, s_vec, hbond_cap, vdw_solv, dg_self


def _pack_readout_inputs(
    loaded_materials: List[Material],
    batch_tasks: List[MaterialPipelineTask],
    task_indices: List[int],
    batch_size: int,
    stacked_samples: np.ndarray,
    np_weights: Dict[str, np.ndarray],
    bg_samples: int,
    async_writer: Optional[AsyncArtifactWriter],
) -> _ReadoutInputs:
    s_fixed, n_pad = 16, 128
    inp = _ReadoutInputs(
        x=np.zeros((batch_size, s_fixed, n_pad, 3), dtype=np.float32),
        z=np.zeros((batch_size, n_pad), dtype=np.float32),
        bq=np.zeros((batch_size, n_pad), dtype=np.float32),
        mask=np.zeros((batch_size, n_pad, 1), dtype=np.float32),
        mol_mask=np.zeros(batch_size, dtype=np.float32),
        delta_e=np.zeros((batch_size, s_fixed), dtype=np.float32),
        dielectric=np.ones(batch_size, dtype=np.float32),
        hbond=np.zeros(batch_size, dtype=np.float32),
        s_vec=np.zeros((batch_size, 8), dtype=np.float32),
        atom_counts=np.zeros((batch_size, 4), dtype=np.float32),
        vdw_solv=np.zeros(batch_size, dtype=np.float32),
        dg_self_assoc=np.zeros(batch_size, dtype=np.float32),
        formal_charge=np.zeros(batch_size, dtype=np.float32),
        is_vacuum=np.zeros(batch_size, dtype=bool),
        temp_k=298.15,
        solvent_names=["vacuum"] * batch_size,
        input_charges=np.zeros((batch_size, n_pad), dtype=np.float32),
        has_input_charges=np.zeros(batch_size, dtype=bool),
    )
    temps: List[float] = []
    for li, oi in enumerate(task_indices):
        mat, task = loaded_materials[li], batch_tasks[oi]
        inp.mol_mask[li] = 1.0
        fq = getattr(task, "formal_charge", None)
        inp.formal_charge[li] = float((fq if fq is not None else getattr(mat, "total_charge", 0.0)) or 0.0)
        m_name = _material_basename(getattr(task, "material_path_or_name", None) or mat.name)
        mat_dir = os.path.join(task.out_dir, m_name)

        if mat.num_sites <= 1 or mat.dimension_mode == "1D_SPHERICAL":
            mat_coords = np.zeros((bg_samples, max(1, mat.num_sites), 3), dtype=np.float32)
        elif stacked_samples.ndim == 4:
            mat_coords = stacked_samples[:bg_samples, li, : mat.num_sites, :]
        else:
            mat_coords = (
                stacked_samples[:bg_samples, : mat.num_sites, :] if stacked_samples.ndim == 3 else stacked_samples
            )

        if (
            async_writer
            and async_writer.enabled
            and getattr(task, "save_artifacts", False)
            and not task.skip_bg
            and np_weights
        ):
            site_names = [s.site_name for s in mat.sites] if mat.sites else [m_name]
            async_writer.write_xyz(
                os.path.join(mat_dir, "trajectory.xyz"), mat_coords, site_names, material_name=m_name
            )
            async_writer.write_npz(os.path.join(mat_dir, "flow_weights.npz"), np_weights)

        n_real = mat.num_sites
        div_conf, delta_e, bq_list, z_list, atom_counts, x_ground, bonds = _get_or_warm_solute_conformers(
            mat, s_fixed=s_fixed
        )
        delta_e = _inject_flow_conformers(div_conf, delta_e, mat, mat_coords, x_ground, bonds, s_fixed)
        inp.x[li, :, :n_real], inp.z[li, :n_real], inp.bq[li, :n_real] = (
            div_conf[:, :n_real],
            z_list[:n_real],
            bq_list[:n_real],
        )
        if n_real > 0 and mat.sites:
            q_in = np.array([float(getattr(s, "charge", 0.0)) for s in mat.sites[:n_real]], dtype=np.float32)
            if np.all(np.isfinite(q_in)) and float(np.max(np.abs(q_in))) > 1e-6:
                inp.input_charges[li, :n_real] = q_in
                inp.has_input_charges[li] = True
        inp.mask[li, :n_real, :], inp.delta_e[li], inp.atom_counts[li] = 1.0, delta_e, atom_counts

        s_name = getattr(task, "solvent_name", None) or "vacuum"
        is_vac = _is_vacuum_solvent(s_name)
        inp.is_vacuum[li] = is_vac
        inp.solvent_names[li] = "vacuum" if is_vac else s_name
        temp_k = float(mat.temperature_k if mat.temperature_k is not None else getattr(task, "temperature_k", 298.15))
        temps.append(temp_k)
        if not is_vac:
            eps_s, s_vec, hb, vdw_s, dg_self = _resolve_solvent_and_pair_terms(mat, task, s_name, temp_k)
            inp.dielectric[li], inp.vdw_solv[li], inp.s_vec[li, :7], inp.hbond[li], inp.dg_self_assoc[li] = (
                eps_s,
                vdw_s,
                s_vec,
                hb,
                dg_self,
            )

    inp.temp_k = float(np.mean(temps)) if temps else 298.15
    return inp


def _evaluate_gpu_readouts(inp: _ReadoutInputs, batch_size: int, eval_loocv: bool) -> _GpuReadouts:
    """Evaluate first-principles EGNN quantum charges -> GPU 3D COSMO-RS + ALPB electrostatics."""
    from dens_city.cdft.cosmo_rs import get_global_cosmo_engine

    del eval_loocv  # KRR empirical residual memorization has been permanently purged.
    if inp.dielectric.size == 0 or not (np.all(np.isfinite(inp.dielectric)) and np.all(inp.dielectric > 0.0)):
        raise ValueError("dielectric_constant Tensor must contain only positive finite values")
    if not (math.isfinite(inp.temp_k) and inp.temp_k > 0.0):
        raise ValueError(f"temperature_k must be explicitly provided as a positive float in Kelvin, got {inp.temp_k}")

    s_fixed, n_pad = 16, 128
    t_x, t_z, t_bq = (
        Tensor(inp.x, dtype=dtypes.float32),
        Tensor(inp.z, dtype=dtypes.float32),
        Tensor(inp.bq, dtype=dtypes.float32),
    )
    t_mask, t_mol_mask = Tensor(inp.mask, dtype=dtypes.float32), Tensor(inp.mol_mask, dtype=dtypes.float32)
    t_delta_e, t_diel = Tensor(inp.delta_e, dtype=dtypes.float32), Tensor(inp.dielectric, dtype=dtypes.float32)
    t_total_q = Tensor(inp.formal_charge, dtype=dtypes.float32)
    Tensor.realize(t_x, t_z, t_bq, t_mask, t_mol_mask, t_delta_e, t_diel, t_total_q)

    x_flat = t_x.reshape(batch_size * s_fixed, n_pad, 3)
    z_flat = t_z.reshape(batch_size, 1, n_pad).expand(batch_size, s_fixed, n_pad).reshape(batch_size * s_fixed, n_pad)
    m_flat = (
        t_mask.reshape(batch_size, 1, n_pad, 1)
        .expand(batch_size, s_fixed, n_pad, 1)
        .reshape(batch_size * s_fixed, n_pad, 1)
    )
    bq_flat = t_bq.reshape(batch_size, 1, n_pad).expand(batch_size, s_fixed, n_pad).reshape(batch_size * s_fixed, n_pad)

    gb_solver = get_global_gb_solver(dielectric_constant=1.0)
    sf_4d = gb_solver.compute_solvent_descriptors(x_flat, z_flat, m_flat, base_charges=bq_flat).reshape(
        batch_size, s_fixed, n_pad, 4
    )

    egnn_model = get_global_egnn_model()
    q_ens_t = egnn_model.predict_ensembled_charges(
        x_ensemble=t_x,
        atomic_numbers=t_z,
        atom_mask=t_mask,
        molecule_mask=t_mol_mask,
        total_charge=t_total_q,
        base_charges=t_bq,
        solvent_features=sf_4d,
        detach_trunk=True,
    )
    u_egnn_t, f_egnn_t = egnn_model.get_jit_evaluator()(t_x[:, 0, :, :].contiguous(), t_z, t_mask, t_mol_mask)
    Tensor.realize(q_ens_t, u_egnn_t, f_egnn_t)

    # First-principles Boltzmann conformer ensemble weighting for mean charges and ALPB diagnostic readout
    q_ens_np = q_ens_t.numpy()
    kbt = 1.98720425864083e-3 * max(50.0, float(inp.temp_k))
    e_int_np = np.asarray(inp.delta_e, dtype=np.float64)
    valid = (e_int_np < 500.0) & np.isfinite(e_int_np)
    w_np = np.zeros((batch_size, s_fixed), dtype=np.float64)
    for bi in range(batch_size):
        if np.any(valid[bi]):
            ev = e_int_np[bi] - np.min(e_int_np[bi, valid[bi]])
            wu = np.where(valid[bi], np.exp(-np.clip(ev / kbt, 0.0, 50.0)), 0.0)
            ws = float(np.sum(wu))
            w_np[bi] = wu / ws if ws > 0.0 else np.eye(1, s_fixed)[0]
        else:
            w_np[bi, 0] = 1.0
    q_mean_np = np.sum(q_ens_np * w_np[:, :, None], axis=1).astype(np.float32)

    # Use input .mol2 partial charges directly for 3D COSMO-RS when provided (WikiSkill Rule 1);
    # fall back to EGNNForceField.predict_ensembled_charges when absent or identically zero.
    cosmo_charges_ens = q_ens_np.copy()
    if inp.has_input_charges.shape[0] == batch_size and inp.input_charges.shape == (batch_size, n_pad):
        for bi in range(batch_size):
            if bool(inp.has_input_charges[bi]):
                cosmo_charges_ens[bi] = inp.input_charges[bi][None, :]

    # GPU-vectorized 3D COSMO-RS solvation free energy (zero KRR, zero Abraham tables, zero neural residual heads)
    cosmo_engine = get_global_cosmo_engine(batch_size=min(64, max(16, batch_size * 4)))
    solv_names = inp.solvent_names if inp.solvent_names else ["vacuum"] * batch_size
    cosmo_out = cosmo_engine.evaluate_solvation_ensemble(
        coords_ens=inp.x,
        atomic_nums=inp.z,
        atom_mask=inp.mask[:, :, 0],
        charges_ens=cosmo_charges_ens,
        internal_energies=inp.delta_e,
        solvent_names=solv_names,
        temp_k=inp.temp_k,
    )
    return _GpuReadouts(
        total_solv=cosmo_out.total_dg_kcal.astype(np.float32),
        gb_mean=cosmo_out.elec_cosmo_kcal.astype(np.float32),
        q_mean=q_mean_np,
        u_egnn=u_egnn_t.numpy(),
        f_egnn=f_egnn_t.numpy(),
    )


def _assemble_batch_results(
    prepared_batch: PreparedMolecularBatch,
    cdft_obs: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float],
    bg_obs: Tuple[np.ndarray, np.ndarray, np.ndarray, float, float],
    inp: _ReadoutInputs,
    readouts: _GpuReadouts,
    t_start: float,
) -> Dict[int, MaterialPipelineResult]:
    _, pressures, ratios, gammas, final_cdft_loss, t_cdft_per_mat = cdft_obs
    mean_e, var_e, mean_log_pxs, bg_loss, t_bg = bg_obs
    results_map = dict(prepared_batch.results_map)
    n_mats = max(1, len(prepared_batch.loaded_materials))
    t_total_per_mat, t_bg_per_mat = (time.perf_counter() - t_start) / n_mats, t_bg / n_mats

    for li, oi in enumerate(prepared_batch.task_indices):
        mat, task = prepared_batch.loaded_materials[li], prepared_batch.tasks[oi]
        n_real, vdw_solv, is_vac = mat.num_sites, float(inp.vdw_solv[li]), bool(inp.is_vacuum[li])
        if n_real > 0:
            quantum_q = [float(q) for q in readouts.q_mean[li, :n_real].tolist()]
            egnn_u = float(readouts.u_egnn[li])
            f_np = readouts.f_egnn[li, :n_real]
            egnn_f_rms = float(np.sqrt(np.mean(f_np**2))) if len(f_np) > 0 else 0.0
            if is_vac:
                dg_born, solv_dg = 0.0, 0.0
            else:
                dg_born = float(readouts.gb_mean[li])
                solv_dg = float(readouts.total_solv[li])
        else:
            dg_born, quantum_q, egnn_u, egnn_f_rms = None, None, None, None
            solv_dg = 0.0 if is_vac else vdw_solv

        m_name = _material_basename(getattr(task, "material_path_or_name", None) or mat.name)
        is_cdft_only = getattr(task, "skip_bg", False)
        results_map[oi] = MaterialPipelineResult(
            material_name=m_name,
            status=(PipelineStatus.SUCCESS_CDFT_ONLY if is_cdft_only else PipelineStatus.SUCCESS).value,
            solute_id=getattr(task, "solute_id", None),
            solute_name=getattr(task, "solute_name", None),
            runtime_seconds=t_total_per_mat,
            bg_runtime_seconds=0.0 if is_cdft_only else t_bg_per_mat,
            bg_final_loss=None if is_cdft_only else bg_loss,
            bg_log_likelihood=None if is_cdft_only else (float(mean_log_pxs[li]) if li < len(mean_log_pxs) else None),
            bg_energy_mean=None if is_cdft_only else (float(mean_e[li]) if li < len(mean_e) else None),
            bg_energy_var=None if is_cdft_only else (float(var_e[li]) if li < len(var_e) else None),
            solvation_free_energy_kcal_mol=solv_dg,
            born_solvation_kcal_mol=dg_born,
            quantum_charges=quantum_q,
            egnn_energy=egnn_u,
            egnn_force_rms=egnn_f_rms,
            krr_residual_kcal_mol=None,
            krr_loocv_residual_kcal_mol=None,
            krr_epistemic_density=None,
            solvent_name=getattr(task, "solvent_name", "vacuum") if task else "vacuum",
            solvent_dielectric=float(inp.dielectric[li]),
            artifact_dir=os.path.join(task.out_dir, m_name),
            **_cdft_fields(mat, pressures[li], ratios[li], gammas[li], final_cdft_loss, t_cdft_per_mat),
        )
    return results_map


def execute_prepared_batch(
    prepared_batch: PreparedMolecularBatch,
    async_writer: Optional[AsyncArtifactWriter] = None,
) -> List[MaterialPipelineResult]:
    """Executes cDFT JIT minimization -> Boltzmann Generator JIT -> EGNN/3D COSMO-RS readouts for a prepared batch."""
    batch_tasks = prepared_batch.tasks
    if not prepared_batch.loaded_materials:
        return [prepared_batch.results_map[i] for i in range(len(batch_tasks))]

    t_start = prepared_batch.t_assembly_start
    _, batched_cdft, energy_fn = _prepare_batch_solvers(prepared_batch)
    cdft_obs = _run_batched_cdft_stage(prepared_batch, batched_cdft, async_writer)
    _, pressures, ratios, gammas, final_cdft_loss, t_cdft_per_mat = cdft_obs

    if all(t.skip_bg for t in batch_tasks):
        results_map = dict(prepared_batch.results_map)
        t_per_mat = (time.perf_counter() - t_start) / max(1, len(prepared_batch.loaded_materials))
        for li, oi in enumerate(prepared_batch.task_indices):
            mat, task = prepared_batch.loaded_materials[li], batch_tasks[oi]
            s_name_val = getattr(task, "solvent_name", "vacuum") or "vacuum"
            is_vac = _is_vacuum_solvent(s_name_val)
            m_name = _material_basename(getattr(task, "material_path_or_name", None) or mat.name)
            results_map[oi] = MaterialPipelineResult(
                material_name=m_name,
                status=PipelineStatus.SUCCESS_CDFT_ONLY.value,
                solute_id=getattr(task, "solute_id", None),
                solute_name=getattr(task, "solute_name", None),
                runtime_seconds=t_per_mat,
                solvation_free_energy_kcal_mol=0.0 if is_vac else getattr(mat, "solvation_free_energy_kcal_mol", None),
                born_solvation_kcal_mol=0.0 if is_vac else None,
                solvent_name=s_name_val,
                solvent_dielectric=1.0 if is_vac else getattr(task, "dielectric_constant", None),
                artifact_dir=os.path.join(task.out_dir, m_name),
                **_cdft_fields(mat, pressures[li], ratios[li], gammas[li], final_cdft_loss, t_cdft_per_mat),
            )
        clean_device_memory()
        return [results_map[i] for i in range(len(batch_tasks))]

    stacked_samples, mean_e, var_e, mean_log_pxs, bg_loss, t_bg, np_weights = _run_batched_boltzmann_stage(
        prepared_batch.loaded_materials, batch_tasks, energy_fn, prepared_batch.batch_size
    )
    bg_samples = batch_tasks[0].bg_samples if batch_tasks else 32
    inp = _pack_readout_inputs(
        prepared_batch.loaded_materials,
        batch_tasks,
        prepared_batch.task_indices,
        prepared_batch.batch_size,
        stacked_samples,
        np_weights,
        bg_samples,
        async_writer,
    )
    readouts = _evaluate_gpu_readouts(inp, prepared_batch.batch_size, getattr(prepared_batch, "eval_loocv", False))
    results_map = _assemble_batch_results(
        prepared_batch, cdft_obs, (mean_e, var_e, mean_log_pxs, bg_loss, t_bg), inp, readouts, t_start
    )
    clean_device_memory()
    return [results_map[i] for i in range(len(batch_tasks))]


def run_benchmark_dataset_pipeline(
    dataset: str = "freesolv",
    database_path: Optional[str | Path] = None,
    results_dir: Optional[str | Path] = None,
    energy_engine: str = "egnn",
    batch_size: int = 64,
    eval_loocv: bool = True,
    save_artifacts: bool = False,
) -> Path:
    """Execute end-to-end batched cDFT/Boltzmann/KRR pipeline across a benchmark dataset."""
    import json
    import re
    from datetime import datetime, timezone

    from dens_city.utils.benchmark_dataset import get_benchmark_dataset

    ds = get_benchmark_dataset(dataset, db_path=database_path)
    entries = ds.load_entries()
    solute_mats = {sid: ds.get_material(sid) for sid in {e.solute_id for e in entries}}

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(results_dir) if results_dir else Path(f"runs/batch_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_log_path = out_dir / "pipeline_summary.jsonl"

    engine_use = energy_engine if energy_engine in ("egnn", "classical") else "egnn"
    effective_bs = max(1, int(batch_size))

    def _resolve_task_name(sid: str, sname: str) -> str:
        mat = solute_mats.get(sid)
        if mat is not None and mat.name:
            return mat.name
        clean_name = re.sub(r"[^\w\-]", "_", sname).strip("_").lower()
        return f"{ds.name}_{sid}_{clean_name}"

    tasks = [
        MaterialPipelineTask(
            material_path_or_name=_resolve_task_name(e.solute_id, e.solute_name),
            material_obj=solute_mats.get(e.solute_id),
            out_dir=str(out_dir),
            bg_batch_size=effective_bs,
            energy_engine=engine_use,
            solvent_name=e.solvent_name,
            dielectric_constant=e.solvent_dielectric,
            solute_id=e.solute_id,
            solute_name=e.solute_name,
            eval_loocv=eval_loocv,
            save_artifacts=save_artifacts,
        )
        for e in entries
    ]
    task_chunks = [tasks[i : i + effective_bs] for i in range(0, len(tasks), effective_bs)]

    results: List[MaterialPipelineResult] = []
    t_batch_start = time.perf_counter()
    async_writer = AsyncArtifactWriter(enabled=save_artifacts)
    prefetcher = AsyncBatchPrefetcher(
        task_chunks=task_chunks,
        batch_size=effective_bs,
        prefetch_depth=2,
        energy_engine=engine_use,
    ).start()
    try:
        with open(jsonl_log_path, "w", encoding="utf-8") as jsonl_file:
            for prepared_batch in prefetcher:
                chunk_results = execute_prepared_batch(
                    prepared_batch=prepared_batch,
                    async_writer=async_writer,
                )
                for res in chunk_results:
                    results.append(res)
                    jsonl_file.write(json.dumps(res.to_dict()) + "\n")
                jsonl_file.flush()
                del chunk_results, prepared_batch
                clean_device_memory()
    finally:
        prefetcher.close()
        async_writer.flush()
        async_writer.close()

    t_batch_total = time.perf_counter() - t_batch_start
    n_success = sum(
        1 for r in results if r.status in (PipelineStatus.SUCCESS.value, PipelineStatus.SUCCESS_CDFT_ONLY.value)
    )
    n_skipped = sum(1 for r in results if r.status == PipelineStatus.SKIPPED_THERMO.value)
    n_failed = sum(
        1
        for r in results
        if r.status
        in (
            PipelineStatus.FAILED_TRAINING.value,
            PipelineStatus.FAILED_TIMEOUT.value,
            PipelineStatus.FAILED_ERROR.value,
        )
    )
    batch_metadata = {
        "total_materials": len(results),
        "successful_materials": n_success,
        "failed_materials": n_failed,
        "skipped_materials": n_skipped,
        "total_wall_time_seconds": float(t_batch_total),
        "materials_per_second": float(len(results) / max(t_batch_total, 1e-6)),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_text(out_dir / "batch_metadata.json", json.dumps(batch_metadata, indent=2))
    return out_dir
