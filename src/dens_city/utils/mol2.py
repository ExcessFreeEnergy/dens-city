"""Tripos .mol2 parsing/writing, force field resolution, and `MaterialLoader` factories."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from dens_city.utils.materials import (
    ATOMIC_NUMBER_TO_SYMBOL,
    ELEMENT_DEFAULTS,
    UNKNOWN_ELEMENT_DEFAULTS,
    AtomSite,
    DimensionMode,
    Material,
    parse_atomic_number,
)
from dens_city.utils.thermo import (
    K_TO_KCAL,
    compute_effective_lj_parameters,
    solve_bulk_density_from_chemical_potential,
    solve_bulk_density_from_pressure,
)

REPO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()), Path.cwd().resolve())
_CANDIDATE_DIRS = (
    REPO_ROOT / "data" / "test_data",
    Path(__file__).resolve().parent.parent / "data" / "test_data",
    Path.cwd() / "data" / "test_data",
)
TEST_DATA_DIR = next((d for d in _CANDIDATE_DIRS if d.exists()), _CANDIDATE_DIRS[0])
FF_JSON_PATH = Path(os.environ.get("FORCEFIELD_JSON", TEST_DATA_DIR / "forcefield_parameters.json"))
_INITIAL_FF_JSON_PATH = FF_JSON_PATH


def parse_mol2_block(
    mol2_text: str,
) -> tuple[list[tuple[str, float, float, float, str, float]], list[tuple[int, int, str]]]:
    """Parse @<TRIPOS>ATOM and @<TRIPOS>BOND sections into (raw_atoms, 0-based bonds)."""
    atoms, bonds, section = [], [], ""
    for line in (mol2_text or "").splitlines():
        if stripped := line.strip():
            if stripped.startswith("@<TRIPOS>"):
                section = stripped.upper()
            elif parts := stripped.split():
                if section.startswith("@<TRIPOS>ATOM"):
                    if len(parts) < 6:
                        raise ValueError(f"Malformed @<TRIPOS>ATOM record: {stripped!r}")
                    q = float(parts[8]) if len(parts) >= 9 else 0.0
                    atoms.append((parts[1], float(parts[2]), float(parts[3]), float(parts[4]), parts[5], q))
                elif section.startswith("@<TRIPOS>BOND"):
                    if len(parts) < 4:
                        raise ValueError(f"Malformed @<TRIPOS>BOND record: {stripped!r}")
                    u, v = int(parts[1]) - 1, int(parts[2]) - 1
                    if u < 0 or v < 0 or u == v:
                        raise ValueError(f"Invalid @<TRIPOS>BOND atom indices: {stripped!r}")
                    bonds.append((u, v, parts[3]))
    for u, v, _ in bonds:
        if u >= len(atoms) or v >= len(atoms):
            raise ValueError(f"Out-of-range @<TRIPOS>BOND atom indices ({u + 1}, {v + 1}) for {len(atoms)} atoms.")
    return atoms, bonds


def format_mol2(
    name: str,
    atoms: Sequence[tuple[str, float, float, float, str, float]],
    bonds: Sequence[tuple[int, int, str]],
    comment: str = "",
    *,
    charge_type: str = "GAFF_CHARGES",
    subst_name: str = "MOL",
    header_comment: str | None = None,
    energy_line: str | None = None,
    include_substructure: bool = True,
) -> str:
    """Canonical Tripos .mol2 serializer shared by generators, datasets, swarm env, and dens-city service."""
    lines = [header_comment] if header_comment else []
    n_subst = 1 if include_substructure else 0
    lines.extend(
        [
            "@<TRIPOS>MOLECULE",
            name,
            f"{len(atoms):>6}{len(bonds):>6}{n_subst:>6}     0     0",
            "SMALL",
            charge_type,
            energy_line if energy_line is not None else "",
            comment,
            "@<TRIPOS>ATOM",
        ]
    )
    lines.extend(
        f"{i:>7} {at:<6} {x:>12.4f} {y:>10.4f} {z:>10.4f} {tp:<8} 1 {subst_name} {q:>12.6f}"
        for i, (at, x, y, z, tp, q) in enumerate(atoms, 1)
    )
    lines.append("@<TRIPOS>BOND")
    lines.extend(f"{i:>6} {a1:>6} {a2:>6} {bt:<4}" for i, (a1, a2, bt) in enumerate(bonds, 1))
    if include_substructure:
        lines.extend(["@<TRIPOS>SUBSTRUCTURE", f"     1 {subst_name:<11} 1 TEMP              0 ****  ****    0 ROOT"])
    lines.append("")
    return "\n".join(lines)


def _pick_float(entry: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    return next((float(entry[k]) for k in keys if entry.get(k) is not None), None)


def resolve_atom_ff_parameters(
    atom_type: str, atomic_num: int, ff_db: dict[str, Any], *, mass_override: float | None = None
) -> tuple[float, float, float, float]:
    """Resolves (sigma_Å, epsilon_kcal_mol, epsilon_K, mass_amu) preserving explicit 0.0 values and unit consistency."""
    def_sigma, def_eps_k, def_mass = ELEMENT_DEFAULTS.get(atomic_num, UNKNOWN_ELEMENT_DEFAULTS)
    entry = ff_db.get(atom_type)
    if entry is None:
        entry = ff_db.get(atom_type.lower())
    ff_entry = entry if isinstance(entry, dict) else {}

    sigma_v = _pick_float(ff_entry, ("sigma_angstrom", "sigma"))
    sigma = def_sigma if sigma_v is None else sigma_v
    eps_k_v, eps_kcal_v = (
        _pick_float(ff_entry, ("epsilon_kelvin", "epsilon_k")),
        _pick_float(ff_entry, ("epsilon_kcal_mol",)),
    )
    if eps_k_v is not None and eps_kcal_v is not None:
        eps_k, eps_kcal = eps_k_v, eps_kcal_v
    elif eps_k_v is not None:
        eps_k, eps_kcal = eps_k_v, eps_k_v * K_TO_KCAL
    elif eps_kcal_v is not None:
        eps_kcal, eps_k = eps_kcal_v, eps_kcal_v / K_TO_KCAL
    else:
        eps_k, eps_kcal = def_eps_k, def_eps_k * K_TO_KCAL

    mass_v = _pick_float(ff_entry, ("mass_amu",)) if mass_override is None else float(mass_override)
    return sigma, eps_kcal, eps_k, def_mass if mass_v is None else mass_v


def _resolve_ff_json_path() -> Path:
    if FF_JSON_PATH != _INITIAL_FF_JSON_PATH:
        return Path(FF_JSON_PATH)
    if env_val := os.environ.get("FORCEFIELD_JSON"):
        return Path(env_val)
    return Path(TEST_DATA_DIR) / "forcefield_parameters.json"


def _extract_dihedrals(n_sites: int, bonds: Sequence[tuple[int, int, str]]) -> list[tuple[int, int, int, int]]:
    adj: dict[int, list[int]] = {}
    for a1, a2, _ in bonds:
        if 0 <= a1 < n_sites and 0 <= a2 < n_sites:
            adj.setdefault(a1, []).append(a2)
            adj.setdefault(a2, []).append(a1)
    dihedrals, seen = [], set()
    for b, nbrs_b in adj.items():
        for a in nbrs_b:
            for c in nbrs_b:
                if c != a:
                    for d in adj.get(c, ()):
                        if d != b and d != a and (quad := (a, b, c, d) if a < d else (d, c, b, a)) not in seen:
                            seen.add(quad)
                            dihedrals.append(quad)
    return dihedrals


def _hydrate_test_data() -> None:
    try:
        from dens_city.utils.test_data_generator import generate_test_data

        generate_test_data(populate_entire_freesolv=False)
    except Exception:
        pass


class MaterialLoader:
    """Loads .mol2/SMILES/RDKit/array inputs, resolves force field parameters, and solves bulk EOS."""

    _ff_cache: dict[str, Any] | None = None
    _ff_cache_path: Path | None = None

    @classmethod
    def get_forcefield_database(cls) -> dict[str, Any]:
        ff_path = _resolve_ff_json_path()
        if cls._ff_cache is None or cls._ff_cache_path != ff_path:
            if not ff_path.exists():
                _hydrate_test_data()
            if not ff_path.exists():
                raise FileNotFoundError(f"Missing forcefield parameters file at {ff_path}")
            cls._ff_cache = json.loads(ff_path.read_text(encoding="utf-8"))
            cls._ff_cache_path = ff_path
        return cls._ff_cache

    @classmethod
    def classify_dimension_mode(cls, sites: Sequence[AtomSite]) -> DimensionMode:
        """Infers 1D_SPHERICAL, 1D_ANGULAR, or 3D_MOLECULAR from inertia tensor eigenvalues."""
        if len(sites) == 1:
            return "1D_SPHERICAL"
        if len(sites) == 2:
            return "1D_ANGULAR"
        masses = np.array([s.mass for s in sites], dtype=np.float64)
        if (total_m := float(np.sum(masses))) <= 0.0:
            return "3D_MOLECULAR"
        coords = np.array([[s.x, s.y, s.z] for s in sites], dtype=np.float64)
        rel = coords - (masses[:, None] * coords).sum(axis=0) / total_m
        inertia = np.eye(3) * float(np.sum(masses * np.sum(rel * rel, axis=1))) - (rel * masses[:, None]).T @ rel
        eigvals = np.sort(np.linalg.eigvalsh(inertia))
        return "1D_ANGULAR" if eigvals[2] > 0.0 and (eigvals[0] / eigvals[2]) < 1e-3 else "3D_MOLECULAR"

    @classmethod
    def _build_material_from_sites_and_bonds(
        cls,
        sites: list[AtomSite],
        bonds: list[tuple[int, int, str]],
        identifier: str = "dynamic_mol",
        temperature_k: float | None = None,
        bulk_density_a3: float | None = None,
        pressure_bar: float | None = None,
        chemical_potential_kbt: float | None = None,
    ) -> Material:
        if not sites:
            raise ValueError(f"No valid atom sites provided for {identifier}")
        eff_sigma, eff_eps_k = compute_effective_lj_parameters(
            [s.sigma for s in sites],
            [s.epsilon_k for s in sites],
            coords=[[s.x, s.y, s.z] for s in sites],
        )
        temp = 300.0 if temperature_k is None else temperature_k
        if bulk_density_a3 is not None:
            density = bulk_density_a3
        elif chemical_potential_kbt is not None:
            density = solve_bulk_density_from_chemical_potential(chemical_potential_kbt, temp, eff_sigma, eff_eps_k)
        elif pressure_bar is not None:
            density = solve_bulk_density_from_pressure(pressure_bar, temp, eff_sigma, eff_eps_k)
        else:
            density = solve_bulk_density_from_chemical_potential(-8.0, temp, eff_sigma, eff_eps_k)

        mat = Material(
            name=identifier,
            identifier=identifier,
            dimension_mode=cls.classify_dimension_mode(sites),
            sites=sites,
            bonds=bonds,
            dihedral_quadruplets=_extract_dihedrals(len(sites), bonds),
            effective_sigma=eff_sigma,
            effective_epsilon_k=eff_eps_k,
            temperature_k=temp,
            bulk_density_a3=density,
        )
        mat.compute_bulk_mu()
        mat.compute_bulk_pressure()
        mat.compute_topological_base_charges()
        return mat

    @classmethod
    def from_mol2_string(
        cls,
        mol2_text: str,
        identifier: str = "dynamic_mol",
        temperature_k: float | None = None,
        bulk_density_a3: float | None = None,
        pressure_bar: float | None = None,
        chemical_potential_kbt: float | None = None,
    ) -> Material:
        ff_db = cls.get_forcefield_database()
        raw_atoms, bonds = parse_mol2_block(mol2_text)
        if not raw_atoms:
            raise ValueError(f"No valid atom sites found in mol2 string for {identifier}")
        sites = [
            AtomSite(
                s_name, at_type, x, y, z, q, *resolve_atom_ff_parameters(at_type, z_num, ff_db), atomic_number=z_num
            )
            for s_name, x, y, z, at_type, q in raw_atoms
            for z_num in (parse_atomic_number(at_type, s_name),)
        ]
        return cls._build_material_from_sites_and_bonds(
            sites, bonds, identifier, temperature_k, bulk_density_a3, pressure_bar, chemical_potential_kbt
        )

    @classmethod
    def from_smiles(cls, smiles: str, identifier: str = "smiles_mol", **eos_kwargs: Any) -> Material:
        from rdkit import Chem

        if (mol := Chem.MolFromSmiles(smiles)) is None:
            raise ValueError(f"Failed to parse SMILES string: '{smiles}'")
        return cls.from_rdkit_mol(mol, identifier=identifier, **eos_kwargs)

    @classmethod
    def from_rdkit_mol(
        cls,
        mol: Any,
        identifier: str = "rdkit_mol",
        temperature_k: float | None = None,
        bulk_density_a3: float | None = None,
        pressure_bar: float | None = None,
        chemical_potential_kbt: float | None = None,
    ) -> Material:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        ff_db, mol_3d = cls.get_forcefield_database(), Chem.Mol(mol)
        if mol_3d.GetNumConformers() == 0:
            mol_3d = Chem.AddHs(mol_3d)
            try:
                res = AllChem.EmbedMolecule(mol_3d, AllChem.ETKDGv3())
            except Exception:
                res = -1
            if res != 0:
                AllChem.EmbedMolecule(mol_3d, randomSeed=42)
            try:
                AllChem.MMFFOptimizeMolecule(mol_3d, maxIters=200)
            except Exception:
                pass
        elif mol_3d.GetNumAtoms() == mol_3d.GetNumHeavyAtoms() and not any(
            a.GetAtomicNum() == 1 for a in mol_3d.GetAtoms()
        ):
            mol_3d = Chem.AddHs(mol_3d, addCoords=True)

        conf, ptable = mol_3d.GetConformer(), Chem.GetPeriodicTable()
        try:
            AllChem.ComputeGasteigerCharges(mol_3d)
        except Exception:
            pass
        sites = []
        for i, atom in enumerate(mol_3d.GetAtoms()):
            pos, at_num, elem = conf.GetAtomPosition(i), atom.GetAtomicNum(), atom.GetSymbol()
            q_str = atom.GetProp("_GasteigerCharge") if atom.HasProp("_GasteigerCharge") else "0.0"
            q = float(q_str) if q_str not in ("nan", "-nan", "inf", "-inf") else 0.0
            ff_vals = resolve_atom_ff_parameters(
                elem, at_num, ff_db, mass_override=float(ptable.GetAtomicWeight(at_num))
            )
            sites.append(
                AtomSite(
                    f"{elem}{i + 1}", elem, float(pos.x), float(pos.y), float(pos.z), q, *ff_vals, atomic_number=at_num
                )
            )

        rdkit_bond_map = {
            Chem.BondType.SINGLE: "1",
            Chem.BondType.DOUBLE: "2",
            Chem.BondType.TRIPLE: "3",
            Chem.BondType.AROMATIC: "ar",
        }
        bonds = [
            (
                b.GetBeginAtomIdx(),
                b.GetEndAtomIdx(),
                "ar" if b.GetIsAromatic() else rdkit_bond_map.get(b.GetBondType(), "1"),
            )
            for b in mol_3d.GetBonds()
        ]
        name = identifier or (mol_3d.GetProp("_Name") if mol_3d.HasProp("_Name") else "rdkit_mol")
        return cls._build_material_from_sites_and_bonds(
            sites, bonds, name, temperature_k, bulk_density_a3, pressure_bar, chemical_potential_kbt
        )

    @classmethod
    def from_raw_arrays(
        cls,
        coords: np.ndarray,
        sigmas: np.ndarray,
        epsilons_k: np.ndarray,
        charges: np.ndarray,
        atomic_numbers: np.ndarray,
        bonds: list[tuple[int, int, str]] | None = None,
        identifier: str = "raw_mol",
        temperature_k: float | None = None,
        bulk_density_a3: float | None = None,
    ) -> Material:
        sites = [
            AtomSite(
                f"A{i + 1}",
                ATOMIC_NUMBER_TO_SYMBOL.get(z := int(atomic_numbers[i]), "X"),
                float(coords[i, 0]),
                float(coords[i, 1]),
                float(coords[i, 2]),
                float(charges[i]),
                float(sigmas[i]),
                float(epsilons_k[i]) * K_TO_KCAL,
                float(epsilons_k[i]),
                ELEMENT_DEFAULTS.get(z, UNKNOWN_ELEMENT_DEFAULTS)[2],
                atomic_number=z,
            )
            for i in range(len(coords))
        ]
        return cls._build_material_from_sites_and_bonds(sites, bonds or [], identifier, temperature_k, bulk_density_a3)

    @classmethod
    def from_mol2_file(cls, file_path: str | Path, identifier: str | None = None, **eos_kwargs: Any) -> Material:
        if not (mol2_path := Path(file_path)).exists():
            raise FileNotFoundError(f"Mol2 file does not exist: {mol2_path}")
        return cls.from_mol2_string(
            mol2_path.read_text(encoding="utf-8"), identifier=identifier or mol2_path.stem, **eos_kwargs
        )

    @classmethod
    def load_material(cls, material_name_or_path: str, **eos_kwargs: Any) -> Material:
        mol2_path = Path(material_name_or_path)
        if not mol2_path.exists():
            mol2_path = Path(TEST_DATA_DIR) / f"{material_name_or_path}.mol2"
        if not mol2_path.exists():
            raise FileNotFoundError(f"Mol2 file does not exist: {mol2_path}")
        return cls.from_mol2_file(mol2_path, identifier=mol2_path.stem, **eos_kwargs)

    @classmethod
    def list_available_materials(cls) -> list[str]:
        data_dir = Path(TEST_DATA_DIR)
        if not data_dir.exists() or not any(data_dir.glob("*.mol2")):
            _hydrate_test_data()
        return sorted(p.stem for p in data_dir.glob("*.mol2")) if data_dir.exists() else []
