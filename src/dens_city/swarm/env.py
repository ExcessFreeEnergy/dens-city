"""
Python interface and ctypes C bridge for the CDFT Swarm PufferLib Environment.
Exposes step, reset, action masking, 3D molecule export to Tripos .mol2, and RDKit conversion.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from dens_city.swarm.spec_loader import SwarmSpecLoader

if TYPE_CHECKING:
    import torch

SWARM_C_DIR = Path(__file__).resolve().parent / "c_src"
LIB_SO_PATH = SWARM_C_DIR / "cdft_swarm_lib.so"

TOTAL_OBS_SIZE = 152
TOTAL_ACTION_MASK_SIZE = 65


def get_sybyl_atom_type(
    z: int,
    is_aromatic: bool = False,
    is_amide: bool = False,
    degree: int = 0,
    has_double_bond: bool = False,
    has_triple_bond: bool = False,
    symbol: Optional[str] = None,
) -> str:
    """Consolidated SYBYL atom type resolution for elements across the periodic table."""
    if z == 14:
        return "Si"
    elif z == 5:
        return "B"
    elif z == 15:
        return "P.3" if not is_aromatic else "P"
    elif z == 53:
        return "I"
    elif z == 9:
        return "F"
    elif z == 17:
        return "Cl"
    elif z == 35:
        return "Br"
    elif z == 1:
        return "H"
    elif z == 16:
        return "S.3" if not is_aromatic else "S.2"
    elif z == 8:
        if degree == 1 or has_double_bond or is_aromatic:
            return "O.2"
        return "O.3"
    elif z == 7:
        if is_amide:
            return "N.am"
        elif is_aromatic:
            return "N.ar"
        elif has_double_bond:
            return "N.2"
        elif has_triple_bond:
            return "N.1"
        return "N.3"
    elif z == 6:
        if is_aromatic:
            return "C.ar"
        elif has_double_bond:
            return "C.2"
        elif has_triple_bond:
            return "C.1"
        return "C.3"
    return symbol or "C"


def assign_sybyl_types_and_gasteiger(mol: Chem.Mol) -> Tuple[List[str], List[float]]:
    """
    Computes SYBYL atom types and Gasteiger partial charges for an RDKit molecule.
    Supports Si (14), B (5), P (15), I (53), C.ar, C.2, C.3, C.1, O.2, O.3, N.am, N.ar, N.1, N.2, N.3, etc.
    """
    num_atoms = mol.GetNumAtoms()
    if num_atoms == 0:
        return [], []

    charges: List[float] = []
    try:
        AllChem.ComputeGasteigerCharges(mol)
        for a in mol.GetAtoms():
            val = a.GetDoubleProp("_GasteigerCharge") if a.HasProp("_GasteigerCharge") else 0.0
            if np.isnan(val) or np.isinf(val):
                val = 0.0
            charges.append(float(val))
    except (ValueError, KeyError, RuntimeError):
        charges = [0.0] * num_atoms

    def _is_amide_n(a: Chem.Atom) -> bool:
        if a.GetAtomicNum() != 7:
            return False
        for nbr in a.GetNeighbors():
            if nbr.GetAtomicNum() == 6:
                for sub_nbr in nbr.GetNeighbors():
                    if sub_nbr.GetIdx() == a.GetIdx():
                        continue
                    if sub_nbr.GetAtomicNum() in (8, 16):
                        b = mol.GetBondBetweenAtoms(nbr.GetIdx(), sub_nbr.GetIdx())
                        if b is not None and b.GetBondType() == Chem.BondType.DOUBLE:
                            return True
        return False

    types: List[str] = []
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        is_aromatic = a.GetIsAromatic()
        deg = a.GetDegree()
        has_double = any(b.GetBondType() == Chem.BondType.DOUBLE for b in a.GetBonds())
        has_triple = any(b.GetBondType() == Chem.BondType.TRIPLE for b in a.GetBonds())
        is_amide = _is_amide_n(a)
        types.append(
            get_sybyl_atom_type(
                z,
                is_aromatic=is_aromatic,
                is_amide=is_amide,
                degree=deg,
                has_double_bond=has_double,
                has_triple_bond=has_triple,
                symbol=a.GetSymbol(),
            )
        )

    return types, charges


def ensure_shared_library() -> Path:
    """Compiles cdft_swarm_lib.so if missing or outdated."""
    c_src = SWARM_C_DIR / "cdft_swarm_lib.c"
    if not c_src.exists():
        raise FileNotFoundError(f"Missing C source at {c_src}")

    c_deps = list(SWARM_C_DIR.glob("*.h")) + [c_src]
    recompile = False
    if not LIB_SO_PATH.exists():
        recompile = True
    else:
        so_mtime = LIB_SO_PATH.stat().st_mtime
        for dep in c_deps:
            if dep.stat().st_mtime > so_mtime:
                recompile = True
                break

    if recompile:
        fd, tmp_name = tempfile.mkstemp(prefix="cdft_swarm_lib.", suffix=".so.tmp", dir=SWARM_C_DIR)
        os.close(fd)
        tmp_so = Path(tmp_name)
        cmd = [
            "gcc",
            "-O3",
            "-shared",
            "-fPIC",
            "-march=native",
            "-fopenmp",
            f"-I{SWARM_C_DIR}",
            str(c_src),
            "-o",
            str(tmp_so),
            "-lm",
        ]
        try:
            subprocess.run(cmd, check=True)
            os.replace(tmp_so, LIB_SO_PATH)
        except BaseException:
            tmp_so.unlink(missing_ok=True)
            raise

    return LIB_SO_PATH


_MECH_LIB_CACHE: Optional[ctypes.CDLL] = None


def evaluate_molecule_mechanics_c99(
    coords: np.ndarray,
    atomic_numbers: np.ndarray,
    bonds: List[Tuple[int, int, int]],
    *,
    masses: Optional[np.ndarray] = None,
    charges: Optional[np.ndarray] = None,
    sigmas: Optional[np.ndarray] = None,
    epsilons_k: Optional[np.ndarray] = None,
    is_aromatic: Optional[np.ndarray] = None,
    bond_rotatable: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Single-source C99 anharmonic AQS mechanics evaluator callable directly from Python / FunnelRanker."""
    global _MECH_LIB_CACHE
    if _MECH_LIB_CACHE is None:
        lib = ctypes.CDLL(str(ensure_shared_library()))
        lib.eval_mol_mechanics_from_arrays.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.eval_mol_mechanics_from_arrays.restype = ctypes.c_int
        _MECH_LIB_CACHE = lib

    n_atoms = int(len(atomic_numbers))
    n_bonds = int(len(bonds))
    pos_c = np.ascontiguousarray(coords, dtype=np.float32).reshape(-1)
    z_c = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
    m_c = (
        np.ascontiguousarray(masses, dtype=np.float32)
        if masses is not None
        else np.array([float(Chem.GetPeriodicTable().GetAtomicWeight(max(1, int(z)))) for z in z_c], dtype=np.float32)
    )
    q_c = (
        np.ascontiguousarray(charges, dtype=np.float32) if charges is not None else np.zeros(n_atoms, dtype=np.float32)
    )
    from dens_city.utils.solvents import _BONDI_RADIUS_A

    s_c = (
        np.ascontiguousarray(sigmas, dtype=np.float32)
        if sigmas is not None
        else np.array([2.0 * _BONDI_RADIUS_A.get(int(z), 1.70) for z in z_c], dtype=np.float32)
    )
    e_c = (
        np.ascontiguousarray(epsilons_k, dtype=np.float32)
        if epsilons_k is not None
        else np.full(n_atoms, 80.0, dtype=np.float32)
    )
    ar_c = (
        np.ascontiguousarray(is_aromatic, dtype=np.int32)
        if is_aromatic is not None
        else np.zeros(n_atoms, dtype=np.int32)
    )
    bu = np.ascontiguousarray([b[0] for b in bonds], dtype=np.int32) if n_bonds > 0 else np.zeros(1, dtype=np.int32)
    bv = np.ascontiguousarray([b[1] for b in bonds], dtype=np.int32) if n_bonds > 0 else np.zeros(1, dtype=np.int32)
    bo = np.ascontiguousarray([b[2] for b in bonds], dtype=np.int32) if n_bonds > 0 else np.zeros(1, dtype=np.int32)
    br = (
        np.ascontiguousarray(bond_rotatable, dtype=np.int32)
        if bond_rotatable is not None
        else np.zeros(max(1, n_bonds), dtype=np.int32)
    )
    out = np.zeros(8, dtype=np.float32)

    rc = _MECH_LIB_CACHE.eval_mol_mechanics_from_arrays(
        n_atoms,
        pos_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        z_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        e_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ar_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        n_bonds,
        bu.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        bv.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        bo.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        br.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        raise RuntimeError(
            f"eval_mol_mechanics_from_arrays failed with code {rc} (n_atoms={n_atoms}, n_bonds={n_bonds})"
        )
    return {
        "youngs_modulus_gpa": float(out[0]),
        "shear_modulus_gpa": float(out[1]),
        "tensile_strength_gpa": float(out[2]),
        "fracture_toughness_mj_m3": float(out[3]),
        "rupture_strain": float(out[4]),
        "intrinsic_density_g_cm3": float(out[5]),
        "gauss_vdw_volume_a3": float(out[6]),
        "hbond_rupture_energy_ev": float(out[7]),
    }


_TARGET_ARGTYPES = [
    ctypes.c_void_p,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_int,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
]

_FRAGMENT_ARGTYPES = [
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint16,
    ctypes.c_float,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint16),
]


class _BaseSwarmEnv:
    """Shared ctypes lifecycle, target broadcast, and fragment registration for CDFT Swarm envs."""

    _ptr_attr: str = ""
    _c_prefix: str = ""
    _CTYPE_SPECS: Tuple[Tuple[List[Any], Any, Tuple[str, ...]], ...] = ()

    def _init_lib(self) -> None:
        self.lib_path = ensure_shared_library()
        self.lib = ctypes.CDLL(str(self.lib_path))
        for argtypes, restype, fn_names in self._CTYPE_SPECS:
            for fn_name in fn_names:
                fn = getattr(self.lib, fn_name)
                fn.argtypes = argtypes
                fn.restype = restype

    def _c_fn(self, suffix: str) -> Any:
        return getattr(self.lib, f"{self._c_prefix}{suffix}")

    def _apply_spec_and_targets(
        self,
        target_spec: Optional[Dict[str, Any]],
        spec_yaml_path: Optional[str | Path],
        spec_path: Optional[str | Path],
        spec_data: Optional[Dict[str, Any]],
    ) -> None:
        actual_spec_path = spec_path or spec_yaml_path
        if actual_spec_path is not None and spec_data is None:
            spec_data = SwarmSpecLoader.load_yaml(actual_spec_path)
        if spec_data is not None:
            if target_spec is None:
                target_spec = SwarmSpecLoader.derive_target_spec(spec_data)
            spec_frags = SwarmSpecLoader.extract_fragments_from_spec(spec_data)
            if spec_frags:
                self.clear_fragments()
                for frag in spec_frags:
                    self.register_fragment(
                        frag,
                        is_scaffold=frag.get("is_scaffold", False),
                        is_cap=frag.get("is_cap", False),
                        is_linker=frag.get("is_linker", False),
                        cost_usd_per_kg=frag.get("cost_usd_per_kg", 50.0),
                        safety_tier=frag.get("safety_tier", 0),
                        fragment_id=frag.get("id"),
                    )
        if target_spec is not None:
            self.set_targets(target_spec)

    def set_targets(self, targets: Dict[str, Any]) -> None:
        """Sets or updates the TargetSpec struct directly in C memory."""
        ptr = getattr(self, self._ptr_attr, None)
        if not ptr:
            return
        self._c_fn("set_targets")(
            ptr,
            ctypes.c_float(float(targets.get("target_elasticity", 0.25))),
            ctypes.c_float(float(targets.get("target_tensile", 0.25))),
            ctypes.c_float(float(targets.get("target_toughness", 0.25))),
            ctypes.c_float(float(targets.get("target_lightweight", 0.25))),
            ctypes.c_float(float(targets.get("max_solvation_kcal", -3.0))),
            ctypes.c_float(float(targets.get("min_wall_pressure_bar", 15.0))),
            ctypes.c_float(float(targets.get("max_molecular_weight", 850.0))),
            ctypes.c_int(int(targets.get("min_valency", 2))),
            ctypes.c_float(float(targets.get("sa_threshold", 4.5))),
            ctypes.c_float(float(targets.get("sa_penalty_slope", 2.0))),
            ctypes.c_float(float(targets.get("target_shear_modulus_proxy", 0.0))),
            ctypes.c_float(float(targets.get("target_precursor_cost_usd", 0.0))),
            ctypes.c_float(float(targets.get("target_safety_tier_penalty", 0.0))),
            ctypes.c_float(float(targets.get("target_hydrophobic_contact_angle", 0.0))),
        )

    def clear_fragments(self) -> int:
        """Clears all dynamically registered fragments from the C environment."""
        ptr = getattr(self, self._ptr_attr, None)
        if ptr:
            return int(self._c_fn("clear_fragments")(ptr))
        return -1

    def get_num_registered_fragments(self) -> int:
        """Returns the number of dynamically registered fragments in C memory."""
        if hasattr(self, "envs"):
            return self.envs[0].get_num_registered_fragments() if self.envs else 0
        ptr = getattr(self, self._ptr_attr, None)
        if ptr:
            return int(self._c_fn("get_num_fragments")(ptr))
        return 0

    def register_fragment(
        self,
        frag_dict: Dict[str, Any],
        is_scaffold: bool = False,
        is_cap: bool = False,
        is_linker: bool = False,
        port_type: int = 0x8000,
        cost_usd_per_kg: float = 0.0,
        safety_tier: int = 1,
        fragment_id: Optional[str] = None,
    ) -> int:
        """Registers a fragment template into the C fragment library."""
        ptr = getattr(self, self._ptr_attr, None)
        if ptr is None:
            return -1

        name = frag_dict.get("name", "frag")
        c_id = (fragment_id or name).encode("utf-8")
        c_name = name.encode("utf-8")
        atoms = frag_dict.get("atoms", [])
        bonds = frag_dict.get("bonds", [])
        ports = frag_dict.get("ports", [])
        num_atoms, num_bonds, num_ports = len(atoms), len(bonds), len(ports)

        return int(
            self._c_fn("register_fragment")(
                ptr,
                c_id,
                c_name,
                ctypes.c_int(1 if is_scaffold else 0),
                ctypes.c_int(1 if is_cap else 0),
                ctypes.c_int(1 if is_linker else 0),
                ctypes.c_uint16(port_type),
                ctypes.c_float(cost_usd_per_kg),
                ctypes.c_int(safety_tier),
                ctypes.c_int(num_atoms),
                (ctypes.c_float * (num_atoms * 3))(*[c for a in atoms for c in a["pos"]]),
                (ctypes.c_int * num_atoms)(*[a["atomic_number"] for a in atoms]),
                (ctypes.c_float * num_atoms)(*[a.get("mass", 12.0) for a in atoms]),
                (ctypes.c_float * num_atoms)(*[a.get("charge", 0.0) for a in atoms]),
                (ctypes.c_float * num_atoms)(*[a.get("sigma", 3.4) for a in atoms]),
                (ctypes.c_float * num_atoms)(*[a.get("epsilon_k", 100.0) for a in atoms]),
                (ctypes.c_int * num_atoms)(*[1 if a.get("is_aromatic", False) else 0 for a in atoms]),
                (ctypes.c_int * num_atoms)(*[a.get("ring_id", 0) for a in atoms]),
                ctypes.c_int(num_bonds),
                (ctypes.c_int * num_bonds)(*[b["atom_u"] for b in bonds]),
                (ctypes.c_int * num_bonds)(*[b["atom_v"] for b in bonds]),
                (ctypes.c_int * num_bonds)(*[b["bond_order"] for b in bonds]),
                (ctypes.c_int * num_bonds)(*[1 if b.get("is_rotatable", False) else 0 for b in bonds]),
                ctypes.c_int(num_ports),
                (ctypes.c_int * num_ports)(*[p["origin_atom"] for p in ports]),
                (ctypes.c_float * (num_ports * 3))(*[c for p in ports for c in p["pos"]]),
                (ctypes.c_float * (num_ports * 3))(*[c for p in ports for c in p["normal"]]),
                (ctypes.c_uint16 * num_ports)(
                    *[
                        p.get("port_type", port_type) if p.get("port_type", 0x8000) != 0x8000 else port_type
                        for p in ports
                    ]
                ),
            )
        )

    def _require_open_ptr(self) -> Any:
        ptr = getattr(self, self._ptr_attr, None)
        if not ptr:
            raise ValueError(f"{type(self).__name__} is closed")
        return ptr

    def close(self) -> None:
        """Frees C environment pointer if owned."""
        ptr = getattr(self, self._ptr_attr, None) if self._ptr_attr else None
        if ptr:
            if getattr(self, "owns_ptr", True):
                self._c_fn("free")(ptr)
            setattr(self, self._ptr_attr, None)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class CDFTSwarmEnv(_BaseSwarmEnv):
    """Gymnasium / PufferLib compatible Python interface for the Stage 1 CDFT Swarm Agent."""

    _ptr_attr = "_env_ptr"
    _c_prefix = "env_"
    _CTYPE_SPECS = (
        ([ctypes.c_uint], ctypes.c_void_p, ("env_create",)),
        ([ctypes.c_void_p], None, ("env_free", "env_reset")),
        (_TARGET_ARGTYPES, None, ("env_set_targets",)),
        (
            [ctypes.c_void_p],
            ctypes.c_float,
            (
                "env_get_r_shear",
                "env_get_r_cost",
                "env_get_r_safety",
                "env_get_r_contact_angle",
                "env_get_score",
                "env_get_perf",
                "env_get_p_wall",
                "env_get_contact_ratio",
                "env_get_omega_solv",
                "env_get_molecular_weight",
                "env_get_rotatable_fraction",
                "env_get_aromatic_density",
                "env_get_pmi_linearity",
                "env_get_youngs_modulus_gpa",
                "env_get_shear_modulus_gpa",
                "env_get_tensile_strength_gpa",
                "env_get_fracture_toughness_mj_m3",
                "env_get_rupture_strain",
                "env_get_intrinsic_density_g_cm3",
                "env_get_gauss_vdw_volume_a3",
                "env_get_hbond_rupture_energy_ev",
            ),
        ),
        (
            [ctypes.c_void_p],
            ctypes.c_int,
            (
                "env_clear_fragments",
                "env_get_num_fragments",
                "env_get_converged",
                "env_get_hbd_count",
                "env_get_hba_count",
                "env_get_num_atoms",
                "env_get_num_bonds",
                "env_get_num_ports",
            ),
        ),
        (_FRAGMENT_ARGTYPES, ctypes.c_int, ("env_register_fragment",)),
        ([ctypes.c_void_p, ctypes.c_float, ctypes.c_float], None, ("env_step",)),
        ([ctypes.c_void_p], ctypes.POINTER(ctypes.c_float), ("env_get_observations", "env_get_rewards")),
        ([ctypes.c_void_p], ctypes.POINTER(ctypes.c_uint8), ("env_get_terminals", "env_get_action_mask")),
        ([ctypes.c_void_p], ctypes.c_uint64, ("env_get_wl_hash",)),
        (
            [ctypes.c_void_p, ctypes.c_int],
            ctypes.c_float,
            (
                "env_get_atom_pos_x",
                "env_get_atom_pos_y",
                "env_get_atom_pos_z",
                "env_get_atom_charge",
                "env_get_atom_sigma",
                "env_get_atom_epsilon_k",
            ),
        ),
        (
            [ctypes.c_void_p, ctypes.c_int],
            ctypes.c_int,
            (
                "env_get_atom_z",
                "env_get_atom_is_aromatic",
                "env_get_bond_u",
                "env_get_bond_v",
                "env_get_bond_order",
            ),
        ),
        (
            [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int),
            ],
            ctypes.c_int,
            ("env_get_atoms_block",),
        ),
        ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)], ctypes.c_int, ("env_get_atom_exclusions",)),
    )

    def __init__(
        self,
        target_spec: Optional[Dict[str, Any]] = None,
        spec_yaml_path: Optional[str | Path] = None,
        spec_path: Optional[str | Path] = None,
        spec_data: Optional[Dict[str, Any]] = None,
        seed: int = 42,
        env_ptr: Optional[ctypes.c_void_p] = None,
        owns_ptr: bool = True,
    ):
        self._env_ptr = None
        self.owns_ptr = env_ptr is None
        self._init_lib()
        if env_ptr is not None:
            self._env_ptr = env_ptr
        else:
            ptr = self.lib.env_create(ctypes.c_uint(seed))
            if not ptr:
                raise RuntimeError("env_create returned NULL")
            self._env_ptr = ptr
        self._apply_spec_and_targets(target_spec, spec_yaml_path, spec_path, spec_data)
        if self.owns_ptr:
            self.reset()

    def reset(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets the environment and returns the initial observation."""
        ptr = self._require_open_ptr()
        self.lib.env_reset(ptr)
        obs_ptr = self.lib.env_get_observations(ptr)
        mask_ptr = self.lib.env_get_action_mask(ptr)
        obs = np.ctypeslib.as_array(obs_ptr, shape=(TOTAL_OBS_SIZE,)).copy()
        mask = np.ctypeslib.as_array(mask_ptr, shape=(TOTAL_ACTION_MASK_SIZE,)).copy()
        return obs, {"action_mask": mask}

    def step(self, action: Tuple[int, int] | np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Executes a single rigid-body assembly action."""
        ptr = self._require_open_ptr()
        self.lib.env_step(ptr, float(action[0]), float(action[1]))

        obs_ptr = self.lib.env_get_observations(self._env_ptr)
        mask_ptr = self.lib.env_get_action_mask(self._env_ptr)
        rew_ptr = self.lib.env_get_rewards(self._env_ptr)
        term_ptr = self.lib.env_get_terminals(self._env_ptr)

        obs = np.ctypeslib.as_array(obs_ptr, shape=(TOTAL_OBS_SIZE,)).copy()
        mask = np.ctypeslib.as_array(mask_ptr, shape=(TOTAL_ACTION_MASK_SIZE,)).copy()
        reward = float(rew_ptr[0])
        terminal = bool(term_ptr[0])

        info = {
            "action_mask": mask,
            "p_wall_bar": float(self.lib.env_get_p_wall(self._env_ptr)),
            "contact_ratio": float(self.lib.env_get_contact_ratio(self._env_ptr)),
            "omega_solv_kcal": float(self.lib.env_get_omega_solv(self._env_ptr)),
            "molecular_weight": float(self.lib.env_get_molecular_weight(self._env_ptr)),
            "rotatable_fraction": float(self.lib.env_get_rotatable_fraction(self._env_ptr)),
            "pmi_linearity": float(self.lib.env_get_pmi_linearity(self._env_ptr)),
            "youngs_modulus_gpa": float(self.lib.env_get_youngs_modulus_gpa(self._env_ptr)),
            "shear_modulus_gpa": float(self.lib.env_get_shear_modulus_gpa(self._env_ptr)),
            "tensile_strength_gpa": float(self.lib.env_get_tensile_strength_gpa(self._env_ptr)),
            "fracture_toughness_mj_m3": float(self.lib.env_get_fracture_toughness_mj_m3(self._env_ptr)),
            "rupture_strain": float(self.lib.env_get_rupture_strain(self._env_ptr)),
            "intrinsic_density_g_cm3": float(self.lib.env_get_intrinsic_density_g_cm3(self._env_ptr)),
            "wl_hash": int(self.lib.env_get_wl_hash(self._env_ptr)),
            "converged": bool(self.lib.env_get_converged(self._env_ptr)),
            "r_shear": float(self.lib.env_get_r_shear(self._env_ptr)),
            "r_cost": float(self.lib.env_get_r_cost(self._env_ptr)),
            "r_safety": float(self.lib.env_get_r_safety(self._env_ptr)),
            "r_contact_angle": float(self.lib.env_get_r_contact_angle(self._env_ptr)),
            "score": float(self.lib.env_get_score(self._env_ptr)),
            "perf": float(self.lib.env_get_perf(self._env_ptr)),
        }

        return obs, reward, terminal, False, info

    @property
    def num_ports(self) -> int:
        return int(self.lib.env_get_num_ports(self._require_open_ptr()))

    @property
    def num_atoms(self) -> int:
        return int(self.lib.env_get_num_atoms(self._require_open_ptr()))

    @property
    def num_bonds(self) -> int:
        return int(self.lib.env_get_num_bonds(self._require_open_ptr()))

    @property
    def hbd_count(self) -> int:
        return int(self.lib.env_get_hbd_count(self._require_open_ptr()))

    @property
    def hba_count(self) -> int:
        return int(self.lib.env_get_hba_count(self._require_open_ptr()))

    @property
    def rotatable_fraction(self) -> float:
        return float(self.lib.env_get_rotatable_fraction(self._require_open_ptr()))

    @property
    def aromatic_density(self) -> float:
        return float(self.lib.env_get_aromatic_density(self._require_open_ptr()))

    @property
    def pmi_linearity(self) -> float:
        return float(self.lib.env_get_pmi_linearity(self._require_open_ptr()))

    @property
    def molecular_weight(self) -> float:
        return float(self.lib.env_get_molecular_weight(self._require_open_ptr()))

    @property
    def youngs_modulus_gpa(self) -> float:
        return float(self.lib.env_get_youngs_modulus_gpa(self._require_open_ptr()))

    @property
    def shear_modulus_gpa(self) -> float:
        return float(self.lib.env_get_shear_modulus_gpa(self._require_open_ptr()))

    @property
    def tensile_strength_gpa(self) -> float:
        return float(self.lib.env_get_tensile_strength_gpa(self._require_open_ptr()))

    @property
    def fracture_toughness_mj_m3(self) -> float:
        return float(self.lib.env_get_fracture_toughness_mj_m3(self._require_open_ptr()))

    @property
    def rupture_strain(self) -> float:
        return float(self.lib.env_get_rupture_strain(self._require_open_ptr()))

    @property
    def intrinsic_density_g_cm3(self) -> float:
        return float(self.lib.env_get_intrinsic_density_g_cm3(self._require_open_ptr()))

    def get_action_mask(self) -> np.ndarray:
        """Returns the binary action mask indicating allowable ports and fragments."""
        mask_ptr = self.lib.env_get_action_mask(self._require_open_ptr())
        return np.ctypeslib.as_array(mask_ptr, shape=(TOTAL_ACTION_MASK_SIZE,)).copy()

    def get_current_rdkit_mol(self) -> Optional[Chem.Mol]:
        """Converts the current C molecular graph into an RDKit 3D molecule."""
        ptr = self._require_open_ptr()
        num_atoms = int(self.lib.env_get_num_atoms(ptr))
        if num_atoms == 0:
            return None

        num_bonds = int(self.lib.env_get_num_bonds(self._env_ptr))
        mol = Chem.RWMol()

        for i in range(num_atoms):
            z = int(self.lib.env_get_atom_z(self._env_ptr, i))
            atom = Chem.Atom(z)
            mol.AddAtom(atom)

        for b in range(num_bonds):
            u = int(self.lib.env_get_bond_u(self._env_ptr, b))
            v = int(self.lib.env_get_bond_v(self._env_ptr, b))
            b_order = int(self.lib.env_get_bond_order(self._env_ptr, b))
            if u < num_atoms and v < num_atoms:
                b_type = Chem.BondType.SINGLE
                if b_order == 2:
                    b_type = Chem.BondType.DOUBLE
                elif b_order == 3:
                    b_type = Chem.BondType.TRIPLE
                elif b_order == 4:
                    b_type = Chem.BondType.AROMATIC
                mol.AddBond(u, v, b_type)

        res = mol.GetMol()
        try:
            Chem.SanitizeMol(res, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        except (ValueError, RuntimeError):
            pass

        conf = Chem.Conformer(num_atoms)
        for i in range(num_atoms):
            px = float(self.lib.env_get_atom_pos_x(self._env_ptr, i))
            py = float(self.lib.env_get_atom_pos_y(self._env_ptr, i))
            pz = float(self.lib.env_get_atom_pos_z(self._env_ptr, i))
            conf.SetAtomPosition(i, (px, py, pz))
        res.AddConformer(conf, assignId=True)

        return res

    def export_mol2_string(self, mol_name: str = "swarm_candidate") -> str:
        """Exports current pseudo-3D assembled molecule as a standard Tripos .mol2 string."""
        from dens_city.utils.materials import ATOMIC_NUMBER_TO_SYMBOL
        from dens_city.utils.mol2 import format_mol2

        ptr = self._require_open_ptr()
        num_atoms = int(self.lib.env_get_num_atoms(ptr))
        num_bonds = int(self.lib.env_get_num_bonds(self._env_ptr))

        mol = self.get_current_rdkit_mol()
        sybyl_types: Optional[List[str]] = None
        charges: Optional[List[float]] = None
        if mol is not None and mol.GetNumAtoms() == num_atoms:
            try:
                sybyl_types, charges = assign_sybyl_types_and_gasteiger(mol)
            except (ValueError, KeyError, RuntimeError, AttributeError):
                pass

        atoms = []
        for i in range(num_atoms):
            z = int(self.lib.env_get_atom_z(self._env_ptr, i))
            is_arom = bool(self.lib.env_get_atom_is_aromatic(self._env_ptr, i))
            sym = ATOMIC_NUMBER_TO_SYMBOL.get(z, "C")
            at_type = (
                sybyl_types[i]
                if sybyl_types is not None and i < len(sybyl_types)
                else get_sybyl_atom_type(z, is_aromatic=is_arom, symbol=sym)
            )
            charge = (
                charges[i]
                if charges is not None and i < len(charges)
                else float(self.lib.env_get_atom_charge(self._env_ptr, i))
            )
            atoms.append(
                (
                    f"{sym}{i + 1}",
                    float(self.lib.env_get_atom_pos_x(self._env_ptr, i)),
                    float(self.lib.env_get_atom_pos_y(self._env_ptr, i)),
                    float(self.lib.env_get_atom_pos_z(self._env_ptr, i)),
                    at_type,
                    charge,
                )
            )

        bonds = [
            (
                int(self.lib.env_get_bond_u(self._env_ptr, b)) + 1,
                int(self.lib.env_get_bond_v(self._env_ptr, b)) + 1,
                "ar" if (bo := int(self.lib.env_get_bond_order(self._env_ptr, b))) == 4 else str(bo),
            )
            for b in range(num_bonds)
        ]
        return format_mol2(mol_name, atoms, bonds, "CDFT Swarm Candidate")

    def get_raw_atom_arrays(self) -> Dict[str, Any]:
        """
        Extracts raw physical parameter arrays directly from C environment memory
        without intermediate file parsing.
        """
        ptr = self._require_open_ptr()
        num_atoms = int(self.lib.env_get_num_atoms(ptr))
        num_bonds = int(self.lib.env_get_num_bonds(self._env_ptr))
        if num_atoms == 0:
            return {
                "num_atoms": 0,
                "coords": np.zeros((0, 3), dtype=np.float32),
                "sigmas": np.zeros((0,), dtype=np.float32),
                "epsilons_k": np.zeros((0,), dtype=np.float32),
                "charges": np.zeros((0,), dtype=np.float32),
                "atomic_numbers": np.zeros((0,), dtype=np.int32),
                "bonds": [],
                "mw": 0.0,
                "p_wall": 0.0,
                "omega_solv": 0.0,
            }

        coords = np.zeros((num_atoms * 3,), dtype=np.float32)
        sigmas = np.zeros((num_atoms,), dtype=np.float32)
        epsilons_k = np.zeros((num_atoms,), dtype=np.float32)
        charges = np.zeros((num_atoms,), dtype=np.float32)
        atomic_numbers = np.zeros((num_atoms,), dtype=np.int32)
        exclusions = np.zeros((num_atoms * num_atoms,), dtype=np.float32)

        c_coords = coords.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        c_sigmas = sigmas.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        c_epsilons = epsilons_k.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        c_charges = charges.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        c_z = atomic_numbers.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        c_excl = exclusions.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        self.lib.env_get_atoms_block(self._env_ptr, c_coords, c_sigmas, c_epsilons, c_charges, c_z)
        self.lib.env_get_atom_exclusions(self._env_ptr, c_excl)

        bonds_list: List[Tuple[int, int, str]] = []
        for b in range(num_bonds):
            u = int(self.lib.env_get_bond_u(self._env_ptr, b))
            v = int(self.lib.env_get_bond_v(self._env_ptr, b))
            b_order = int(self.lib.env_get_bond_order(self._env_ptr, b))
            b_str = "ar" if b_order == 4 else str(b_order)
            bonds_list.append((u, v, b_str))

        return {
            "num_atoms": num_atoms,
            "coords": coords.reshape((num_atoms, 3)),
            "sigmas": sigmas,
            "epsilons_k": epsilons_k,
            "charges": charges,
            "atomic_numbers": atomic_numbers,
            "exclusions": exclusions.reshape((num_atoms, num_atoms)),
            "bonds": bonds_list,
            "mw": float(self.lib.env_get_molecular_weight(self._env_ptr)),
            "p_wall": float(self.lib.env_get_p_wall(self._env_ptr)),
            "contact_ratio": float(self.lib.env_get_contact_ratio(self._env_ptr)),
            "omega_solv": float(self.lib.env_get_omega_solv(self._env_ptr)),
            "pmi_linearity": float(self.lib.env_get_pmi_linearity(self._env_ptr)),
            "aromatic_density": float(self.lib.env_get_aromatic_density(self._env_ptr)),
            "rotatable_fraction": float(self.lib.env_get_rotatable_fraction(self._env_ptr)),
            "youngs_modulus_gpa": float(self.lib.env_get_youngs_modulus_gpa(self._env_ptr)),
            "shear_modulus_gpa": float(self.lib.env_get_shear_modulus_gpa(self._env_ptr)),
            "tensile_strength_gpa": float(self.lib.env_get_tensile_strength_gpa(self._env_ptr)),
            "fracture_toughness_mj_m3": float(self.lib.env_get_fracture_toughness_mj_m3(self._env_ptr)),
            "rupture_strain": float(self.lib.env_get_rupture_strain(self._env_ptr)),
            "intrinsic_density_g_cm3": float(self.lib.env_get_intrinsic_density_g_cm3(self._env_ptr)),
            "wl_hash": int(self.lib.env_get_wl_hash(self._env_ptr)),
        }


class VectorizedSwarmEnv(_BaseSwarmEnv):
    """
    High-performance C-native multi-environment batch pool utilizing OpenMP parallelism.
    Maintains zero-copy PyTorch tensor buffers mapped directly onto 64-byte aligned C memory.
    """

    _ptr_attr = "_vec_ptr"
    _c_prefix = "vec_swarm_"
    _CTYPE_SPECS = (
        ([ctypes.c_int, ctypes.c_uint], ctypes.c_void_p, ("vec_swarm_create",)),
        (_TARGET_ARGTYPES, None, ("vec_swarm_set_targets",)),
        ([ctypes.c_void_p], ctypes.c_int, ("vec_swarm_clear_fragments",)),
        (_FRAGMENT_ARGTYPES, ctypes.c_int, ("vec_swarm_register_fragment",)),
        ([ctypes.c_void_p], None, ("vec_swarm_reset", "vec_swarm_step", "vec_swarm_free")),
        (
            [ctypes.c_void_p],
            ctypes.c_void_p,
            (
                "vec_swarm_get_obs",
                "vec_swarm_get_actions",
                "vec_swarm_get_rewards",
                "vec_swarm_get_terminals",
                "vec_swarm_get_action_masks",
                "vec_swarm_get_p_walls",
                "vec_swarm_get_contact_ratios",
                "vec_swarm_get_omega_solvs",
                "vec_swarm_get_molecular_weights",
                "vec_swarm_get_rotatable_fractions",
                "vec_swarm_get_pmi_linearities",
                "vec_swarm_get_sa_scores",
                "vec_swarm_get_r_sa_penalties",
                "vec_swarm_get_converged",
                "vec_swarm_get_wl_hashes",
            ),
        ),
        ([ctypes.c_void_p, ctypes.c_int], ctypes.c_void_p, ("vec_swarm_get_env_ptr",)),
    )
    _VEC_BUFFER_SPECS = (
        ("_c_obs", "get_obs", ctypes.c_float, TOTAL_OBS_SIZE),
        ("_c_act", "get_actions", ctypes.c_float, 2),
        ("_c_rew", "get_rewards", ctypes.c_float, 1),
        ("_c_term", "get_terminals", ctypes.c_uint8, 1),
        ("_c_mask", "get_action_masks", ctypes.c_uint8, TOTAL_ACTION_MASK_SIZE),
        ("_c_pwall", "get_p_walls", ctypes.c_float, 1),
        ("_c_cratio", "get_contact_ratios", ctypes.c_float, 1),
        ("_c_solv", "get_omega_solvs", ctypes.c_float, 1),
        ("_c_mw", "get_molecular_weights", ctypes.c_float, 1),
        ("_c_rot", "get_rotatable_fractions", ctypes.c_float, 1),
        ("_c_pmi", "get_pmi_linearities", ctypes.c_float, 1),
        ("_c_sa", "get_sa_scores", ctypes.c_float, 1),
        ("_c_rsa", "get_r_sa_penalties", ctypes.c_float, 1),
        ("_c_conv", "get_converged", ctypes.c_int, 1),
        ("_c_wl", "get_wl_hashes", ctypes.c_uint64, 1),
    )

    def __init__(
        self,
        num_envs: int = 16,
        spec_yaml_path: Optional[str | Path] = None,
        spec_path: Optional[str | Path] = None,
        spec_data: Optional[Dict[str, Any]] = None,
        target_spec: Optional[Dict[str, float]] = None,
        seed: int = 42,
    ):
        self.num_envs = num_envs
        self.obs_size = TOTAL_OBS_SIZE
        self.action_mask_size = TOTAL_ACTION_MASK_SIZE
        self.num_atns = 2
        self.envs: List[CDFTSwarmEnv] = []
        self._vec_ptr = None

        self._init_lib()
        vec_ptr = self.lib.vec_swarm_create(num_envs, ctypes.c_uint(seed))
        if not vec_ptr:
            raise RuntimeError("vec_swarm_create returned NULL")
        self._vec_ptr = vec_ptr
        self._bind_vec_tensors(num_envs)
        envs: List[CDFTSwarmEnv] = []
        for i in range(num_envs):
            e_ptr = self.lib.vec_swarm_get_env_ptr(self._vec_ptr, i)
            if not e_ptr:
                raise RuntimeError(f"vec_swarm_get_env_ptr returned NULL for index {i}")
            envs.append(CDFTSwarmEnv(env_ptr=e_ptr, owns_ptr=False, seed=seed + i * 1000))
        self.envs = envs
        self._apply_spec_and_targets(target_spec, spec_yaml_path, spec_path, spec_data)

    def _bind_vec_tensors(self, num_envs: int) -> None:
        import torch

        for attr_name, fn_suffix, c_type, mul in self._VEC_BUFFER_SPECS:
            addr = self._c_fn(fn_suffix)(self._vec_ptr)
            if not addr:
                raise RuntimeError(f"{self._c_prefix}{fn_suffix} returned NULL")
            setattr(self, attr_name, (c_type * (num_envs * mul)).from_address(addr))

        self.obs_tensor = torch.frombuffer(self._c_obs, dtype=torch.float32).reshape(num_envs, TOTAL_OBS_SIZE)
        self.actions_tensor = torch.frombuffer(self._c_act, dtype=torch.float32).reshape(num_envs, 2)
        self.rewards_tensor = torch.frombuffer(self._c_rew, dtype=torch.float32)
        self.terminals_tensor = torch.frombuffer(self._c_term, dtype=torch.uint8)
        self.masks_tensor = torch.frombuffer(self._c_mask, dtype=torch.uint8).reshape(num_envs, TOTAL_ACTION_MASK_SIZE)

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Resets all parallel environments in pure C with OpenMP."""
        ptr = self._require_open_ptr()
        self.lib.vec_swarm_reset(ptr)
        return self.obs_tensor.clone(), self.masks_tensor.float().clone()

    def step(
        self, actions: torch.Tensor | np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[Optional[Dict[str, Any]]]]:
        """Executes a vectorized parallel step across all N environments in pure C OpenMP."""
        import torch

        ptr = self._require_open_ptr()
        if isinstance(actions, torch.Tensor):
            self.actions_tensor.copy_(actions.float())
        else:
            self.actions_tensor.copy_(torch.from_numpy(np.asarray(actions, dtype=np.float32)))

        self.lib.vec_swarm_step(ptr)

        terminals = self.terminals_tensor.float()

        # Zero-allocation info extraction: only populate dictionaries for completed/terminal episodes
        infos: List[Optional[Dict[str, Any]]] = [None] * self.num_envs
        term_indices = torch.nonzero(self.terminals_tensor).squeeze(-1)
        if term_indices.numel() > 0:
            indices_list = term_indices.tolist() if term_indices.dim() > 0 else [term_indices.item()]
            for idx in indices_list:
                infos[idx] = {
                    "p_wall_bar": float(self._c_pwall[idx]),
                    "contact_ratio": float(self._c_cratio[idx]),
                    "omega_solv_kcal": float(self._c_solv[idx]),
                    "molecular_weight": float(self._c_mw[idx]),
                    "rotatable_fraction": float(self._c_rot[idx]),
                    "pmi_linearity": float(self._c_pmi[idx]),
                    "sa_score": float(self._c_sa[idx]),
                    "r_sa_penalty": float(self._c_rsa[idx]),
                    "wl_hash": int(self._c_wl[idx]),
                    "converged": bool(self._c_conv[idx]),
                }

        return (
            self.obs_tensor,
            self.rewards_tensor,
            terminals,
            self.masks_tensor.float(),
            infos,
        )

    def export_best_candidate_mol2(self, env_idx: int, mol_name: str = "candidate") -> str:
        """Exports Tripos .mol2 string of current molecule in environment env_idx."""
        self._require_open_ptr()
        return self.envs[env_idx].export_mol2_string(mol_name)

    def close(self) -> None:
        """Invalidates child wrappers, releases tensor views, and frees C resources."""
        for sub in self.envs:
            sub._env_ptr = None
        self.envs.clear()
        for attr in ("obs_tensor", "actions_tensor", "rewards_tensor", "terminals_tensor", "masks_tensor"):
            setattr(self, attr, None)
        for attr_name, *_ in self._VEC_BUFFER_SPECS:
            setattr(self, attr_name, None)
        super().close()
