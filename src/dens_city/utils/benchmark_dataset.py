"""
Unified Solvation Benchmark Dataset Loader & Format Adapters.
Unifies FreeSolv, Solv@TUM (Solvatum), and arbitrary CSV/TSV/JSON/JSONL/SDF datasets
behind a single `SolvationDataset` loader and `DatasetFormatAdapter` seam.
"""

from __future__ import annotations

import csv
import json
import logging
import pickle
import re
import tarfile
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence

from dens_city.runtime_helpers import atomic_copy_file, atomic_write_text
from dens_city.utils.materials import Material
from dens_city.utils.mol2 import MaterialLoader, format_mol2
from dens_city.utils.solvents import get_solvent_dielectric, get_solvent_properties, normalize_solvent_name

logger = logging.getLogger(__name__)
RT_LN10_KCAL_MOL: float = 1.36423297

_FIELD_ALIASES: Dict[str, tuple[str, ...]] = {
    "solute_id": (
        "solute_id",
        "id",
        "compound_id",
        "mol_id",
        "molecule_id",
        "cid",
        "_name",
        "name",
        "compound",
        "solute",
    ),
    "solute_name": (
        "solute_name",
        "compound_name",
        "molecule_name",
        "mol_name",
        "iupac",
        "iupac_name",
        "common_name",
        "name",
        "compound",
        "title",
    ),
    "smiles": ("smiles", "canonical_smiles", "smiles_str", "structure", "smiles_string", "isosmiles", "mol"),
    "solvent": ("solvent", "solvent_name", "solvent_id", "solv", "solvent_formula"),
    "dielectric": ("solvent_dielectric", "dielectric", "epsilon", "epsilon_r", "eps", "dielectric_constant"),
    "expt_dg": (
        "expt",
        "expt_dg_solv",
        "expt_dg",
        "dg",
        "dg_solv",
        "delta_g",
        "dg_solv_expt",
        "experimental",
        "expt_val",
        "calc_dg_solv_expt",
        "f_expt",
    ),
    "uncertainty": ("expt_uncertainty", "uncertainty", "dexpt", "dcalc", "error", "std", "sem", "sigma"),
    "calc_dg": ("calc", "calc_dg_solv", "calc_dg", "baseline", "gaff"),
    "charge": ("charge", "formal_charge", "net_charge"),
}


@dataclass
class SolvationBenchmarkEntry:
    """Represents a single experimental or calculated solute-solvent solvation measurement."""

    solute_id: str
    solute_name: str
    solvent_name: str
    solvent_dielectric: float
    expt_dG_solv: float  # kcal/mol
    expt_uncertainty: Optional[float] = None
    calc_dG_solv: Optional[float] = None
    smiles: Optional[str] = None
    formula: Optional[str] = None
    charge: float = 0.0
    properties: Dict[str, Any] = field(default_factory=dict)


def find_repo_root() -> Path:
    """Walk up from this file to locate the repository root containing pyproject.toml."""
    return next((p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()), Path.cwd().resolve())


def resolve_external_roots(repo_root: Optional[Path] = None) -> List[Path]:
    """Return deduplicated candidate repository roots (including main repo when in .worktrees/)."""
    raw = [Path(repo_root).resolve()] if repo_root is not None else [Path.cwd().resolve(), find_repo_root()]
    cands = [
        cand
        for base in raw
        for cand in (base, base.parent.parent if base.parent.name == ".worktrees" else None)
        if cand is not None
    ]
    return list(dict.fromkeys(cands))


def resolve_freesolv_dir(repo_root: Optional[Path] = None) -> Path:
    """Resolve the populated FreeSolv submodule directory."""
    return _resolve_candidate(
        repo_root,
        (
            "FreeSolv/database.pickle",
            "FreeSolv/mol2files_gaff.tar.gz",
            "external/FreeSolv/database.pickle",
            "external/FreeSolv/mol2files_gaff.tar.gz",
        ),
    ).parent


def _resolve_candidate(repo_root: Optional[Path], rel_paths: tuple[str, ...]) -> Path:
    cands = [r / rel for r in resolve_external_roots(repo_root) for rel in rel_paths]
    return next((c for c in cands if c.exists()), cands[0])


def resolve_freesolv_db(repo_root: Optional[Path] = None) -> Path:
    """Resolve the canonical FreeSolv database.pickle path under FreeSolv (or external/FreeSolv or data/)."""
    return _resolve_candidate(
        repo_root,
        (
            "FreeSolv/database.pickle",
            "FreeSolv/primary-data/database.pickle",
            "external/FreeSolv/database.pickle",
            "external/FreeSolv/primary-data/database.pickle",
            "data/database.pickle",
        ),
    )


def resolve_solvatum_sdf(repo_root: Optional[Path] = None) -> Path:
    """Resolve the canonical solvatum.sdf path under Solvatum (or external/Solvatum or data/)."""
    return _resolve_candidate(
        repo_root,
        (
            "Solvatum/solvatum/data/solvatum.sdf",
            "Solvatum/data/solvatum.sdf",
            "external/Solvatum/solvatum/data/solvatum.sdf",
            "external/Solvatum/data/solvatum.sdf",
            "data/solvatum.sdf",
        ),
    )


def extract_freesolv_mol2_archive(repo_root: Optional[Path] = None) -> Path:
    """Idempotently extract FreeSolv mol2files_gaff.tar.gz with sentinel completion guard."""
    roots = resolve_external_roots(repo_root)
    data_dir = roots[0] / "data"
    mol2_dir = data_dir / "mol2files_gaff"
    sentinel = mol2_dir / ".extracted.ok"
    if sentinel.exists() or (mol2_dir.exists() and len(list(mol2_dir.glob("*.mol2"))) >= 600):
        return mol2_dir
    freesolv_dir = resolve_freesolv_dir(repo_root)
    if (freesolv_dir / "mol2files_gaff").exists() and len(
        list((freesolv_dir / "mol2files_gaff").glob("*.mol2"))
    ) >= 600:
        return freesolv_dir / "mol2files_gaff"
    for tp in (freesolv_dir / "mol2files_gaff.tar.gz", *(r / "data" / "mol2files_gaff.tar.gz" for r in roots)):
        if tp.exists():
            data_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=str(data_dir), prefix=".extract_gaff_") as tmp_dir:
                with tarfile.open(tp, "r:gz") as tar:
                    tar.extractall(path=tmp_dir, filter="data") if hasattr(tarfile, "data_filter") else tar.extractall(
                        path=tmp_dir
                    )
                src_mol2 = Path(tmp_dir) / "mol2files_gaff"
                mol2_dir.mkdir(parents=True, exist_ok=True)
                for f in (src_mol2 if src_mol2.exists() else Path(tmp_dir)).glob("*.mol2"):
                    if not (mol2_dir / f.name).exists():
                        atomic_copy_file(f, mol2_dir / f.name)
                atomic_write_text(sentinel, "ok\n")
            return mol2_dir
    return mol2_dir


def _gaff_atom_type(atom: Any) -> str:
    sym, hyb, arom, nbrs = atom.GetSymbol(), str(atom.GetHybridization()), atom.GetIsAromatic(), atom.GetNeighbors()
    if sym == "C":
        return "ca" if arom else ("c3" if hyb == "SP3" else ("c2" if hyb == "SP2" else "c1"))
    if sym == "N":
        return "na" if arom else ("n3" if hyb == "SP3" else "n2")
    if sym == "O":
        return (
            "oa" if arom else ("oh" if any(n.GetSymbol() == "H" for n in nbrs) else ("os" if len(nbrs) >= 2 else "o"))
        )
    if sym == "H":
        return (
            "ha"
            if nbrs and nbrs[0].GetIsAromatic()
            else ({"O": "ho", "N": "hn", "S": "hs"}.get(nbrs[0].GetSymbol(), "hc") if nbrs else "hc")
        )
    return sym.lower() if sym in ("F", "Cl", "Br", "I") else (("ss" if arom else "s") if sym == "S" else sym)


def _compute_mol2_partial_charges(mol: Any) -> tuple[list[float], str]:
    """Compute physical partial atomic charges (MMFF94 with Gasteiger-Marsili PEOE fallback)."""
    import math as _math

    from rdkit.Chem import AllChem

    n = mol.GetNumAtoms()
    formal_q = float(sum(a.GetFormalCharge() for a in mol.GetAtoms()))
    if n == 0:
        return [], "NO_CHARGES"
    try:
        mp = AllChem.MMFFGetMoleculeProperties(mol)
        if mp is not None:
            raw = [float(mp.GetMMFFPartialCharge(i)) for i in range(n)]
            if all(_math.isfinite(q) for q in raw) and (max(abs(q) for q in raw) > 1e-6 or n == 1):
                shift = (sum(raw) - formal_q) / float(n)
                return [q - shift for q in raw], "MMFF94_CHARGES"
    except Exception:
        pass
    try:
        AllChem.ComputeGasteigerCharges(mol)
        raw = []
        for a in mol.GetAtoms():
            val = 0.0
            if a.HasProp("_GasteigerCharge"):
                try:
                    f = float(a.GetProp("_GasteigerCharge"))
                    if _math.isfinite(f):
                        val = f
                except ValueError:
                    val = 0.0
            raw.append(val)
        shift = (sum(raw) - formal_q) / float(n)
        return [q - shift for q in raw], "GASTEIGER_CHARGES"
    except Exception:
        return [formal_q / float(n)] * n, "NO_CHARGES"


def rdkit_mol_to_tripos_mol2(mol: Any, name: str) -> str:
    """Convert an RDKit 3D molecule to a Tripos .mol2 string with Sybyl/GAFF atom types and physical charges."""
    conf = mol.GetConformer()
    charges, charge_type = _compute_mol2_partial_charges(mol)
    atoms = [
        (f"{a.GetSymbol()}{i + 1}", float(p.x), float(p.y), float(p.z), _gaff_atom_type(a), float(charges[i]))
        for i, a in enumerate(mol.GetAtoms())
        for p in (conf.GetAtomPosition(i),)
    ]
    bonds = [
        (
            b.GetBeginAtomIdx() + 1,
            b.GetEndAtomIdx() + 1,
            "ar" if b.GetIsAromatic() else str(int(b.GetBondTypeAsDouble())),
        )
        for b in mol.GetBonds()
    ]
    return format_mol2(name, atoms, bonds, charge_type=charge_type, subst_name="<1>", include_substructure=False)


def _ensure_3d_mol(mol: Any) -> Any:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol_3d = Chem.Mol(mol)
    if mol_3d.GetNumConformers() == 0:
        mol_3d = Chem.AddHs(mol_3d)
        status = AllChem.EmbedMolecule(mol_3d, randomSeed=42)
        if status == -1:
            status = AllChem.EmbedMolecule(mol_3d, useRandomCoords=True, randomSeed=42)
        AllChem.Compute2DCoords(mol_3d) if status == -1 else AllChem.MMFFOptimizeMolecule(mol_3d, maxIters=100)
    return mol_3d


def _mol_from_smiles(smiles: Optional[str]) -> Optional[Any]:
    if not smiles:
        return None
    try:
        from rdkit import Chem

        return Chem.MolFromSmiles(smiles)
    except Exception as exc:
        logger.warning("Failed to parse SMILES %s: %s", smiles, exc)
        return None


def _slug(text: str, default: str = "") -> str:
    return re.sub(r"[^\w\-]", "_", str(text)).strip("_") or default


class DatasetFormatAdapter(Protocol):
    """Adapter seam encapsulating format-specific parsing, lookup, and .mol2 export."""

    def bind(self, db_path: Path, repo_root: Path) -> None: ...
    def load_entries(self) -> List[SolvationBenchmarkEntry]: ...
    def load_solutes(self, entries: Sequence[SolvationBenchmarkEntry]) -> Dict[str, Dict[str, Any]]: ...
    def material_identifier(self, solute_id: str) -> str: ...
    def find_material_file(self, solute_id: str) -> Optional[Path]: ...
    def get_rdkit_mol(self, solute_id: str) -> Optional[Any]: ...
    def export_mol2_files(
        self, dest_dir: Path, solutes: Dict[str, Dict[str, Any]], max_molecules: Optional[int]
    ) -> int: ...


class _BoundAdapter:
    def __init__(self, db_path: Optional[Path] = None, repo_root: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else Path()
        self.repo_root = Path(repo_root) if repo_root is not None else Path.cwd()

    def bind(self, db_path: Path, repo_root: Path) -> None:
        self.db_path, self.repo_root = Path(db_path), Path(repo_root)

    def load_solutes(self, entries: Sequence[SolvationBenchmarkEntry]) -> Dict[str, Dict[str, Any]]:
        solutes: Dict[str, Dict[str, Any]] = {}
        for e in entries:
            solutes.setdefault(
                e.solute_id,
                {
                    "id": e.solute_id,
                    "name": e.solute_name,
                    "smiles": e.smiles,
                    "formula": e.formula,
                    "properties": e.properties,
                },
            )
        return solutes

    def material_identifier(self, solute_id: str) -> str:
        return solute_id

    def get_rdkit_mol(self, solute_id: str) -> Optional[Any]:
        return None


class FreeSolvAdapter(_BoundAdapter):
    """Format adapter for FreeSolv database.pickle + mol2files_gaff archive."""

    def __init__(self, db_path: Optional[Path] = None, repo_root: Optional[Path] = None) -> None:
        super().__init__(db_path, repo_root)
        self._raw_cache: Optional[Dict[str, Any]] = None

    def _load_raw(self) -> Dict[str, Any]:
        if self._raw_cache is None:
            if not self.db_path.exists():
                raise FileNotFoundError(f"FreeSolv database not found at {self.db_path}")
            with open(self.db_path, "rb") as f:
                self._raw_cache = pickle.load(f, encoding="latin1")
        return self._raw_cache

    def load_entries(self) -> List[SolvationBenchmarkEntry]:
        entries: List[SolvationBenchmarkEntry] = []
        for sid, d in self._load_raw().items():
            if "expt" not in d:
                raise ValueError(f"FreeSolv entry '{sid}' missing required 'expt' target.")
            entries.append(
                SolvationBenchmarkEntry(
                    solute_id=sid,
                    solute_name=d.get("iupac", sid),
                    solvent_name="WATER",
                    solvent_dielectric=78.4,
                    expt_dG_solv=float(d["expt"]),
                    expt_uncertainty=_opt_float(d.get("dexpt", d.get("dcalc"))),
                    calc_dG_solv=_opt_float(d.get("calc")),
                    smiles=d.get("smiles"),
                    formula=d.get("formula"),
                    properties=d,
                )
            )
        return entries

    def load_solutes(self, entries: Sequence[SolvationBenchmarkEntry]) -> Dict[str, Dict[str, Any]]:
        return self._load_raw()

    def find_material_file(self, solute_id: str) -> Optional[Path]:
        fdir = resolve_freesolv_dir(self.repo_root)
        for r in resolve_external_roots(self.repo_root):
            if hit := next(
                (
                    p
                    for p in (
                        r / "data" / "test_data" / f"{solute_id}.mol2",
                        fdir / "mol2files_gaff" / f"{solute_id}.mol2",
                        r / "data" / "mol2files_gaff" / f"{solute_id}.mol2",
                    )
                    if p.exists()
                ),
                None,
            ):
                return hit
        cand = extract_freesolv_mol2_archive(self.repo_root) / f"{solute_id}.mol2"
        return cand if cand.exists() else None

    def export_mol2_files(
        self, dest_dir: Path, solutes: Dict[str, Dict[str, Any]], max_molecules: Optional[int]
    ) -> int:
        mol2_dir = extract_freesolv_mol2_archive(self.repo_root)
        if not mol2_dir.exists():
            return 0
        files = sorted(mol2_dir.glob("*.mol2"))[:max_molecules]
        for f in files:
            if not (dst := dest_dir / f.name).exists():
                atomic_copy_file(f, dst)
        return len(files)


def _sdf_prop(mol: Any, key: str, default: Optional[str] = None) -> Optional[str]:
    return mol.GetProp(key) if mol.HasProp(key) else default


class SolvatumAdapter(_BoundAdapter):
    """Format adapter for Solv@TUM (Solvatum) multi-solvent SDF database."""

    def __init__(self, db_path: Optional[Path] = None, repo_root: Optional[Path] = None) -> None:
        super().__init__(db_path, repo_root)
        self._mols: Optional[List[Any]] = None
        self._mol_index: Optional[Dict[str, Any]] = None

    def _load_sdf(self) -> List[Any]:
        if self._mols is None:
            from rdkit import Chem

            if not self.db_path.exists():
                raise FileNotFoundError(f"Solvatum SDF database not found at {self.db_path}")
            self._mols = [m for m in Chem.SDMolSupplier(str(self.db_path), removeHs=False) if m is not None]
        return self._mols

    def _get_mol_index(self) -> Dict[str, Any]:
        if self._mol_index is None:
            idx: Dict[str, Any] = {}
            for mol in self._load_sdf():
                if m_id := _sdf_prop(mol, "_Name", ""):
                    idx[m_id] = idx[f"solvatum_{m_id}".lower()] = mol
                if m_name := _sdf_prop(mol, "Name", ""):
                    idx[m_name.upper()] = mol
            self._mol_index = idx
        return self._mol_index

    def _find_mol(self, solute_id: str) -> Optional[Any]:
        idx = self._get_mol_index()
        return idx.get(solute_id) or idx.get(solute_id.upper()) or idx.get(solute_id.lower())

    def load_entries(self) -> List[SolvationBenchmarkEntry]:
        entries: List[SolvationBenchmarkEntry] = []
        for mol in self._load_sdf():
            sid = _sdf_prop(mol, "_Name") or f"solvatum_{len(entries)}"
            sname = _sdf_prop(mol, "Name") or sid
            smiles, formula, charge = (
                _sdf_prop(mol, "SMILES"),
                _sdf_prop(mol, "Molecular Formula"),
                _opt_float(_sdf_prop(mol, "Charge")),
            )
            for prop in mol.GetPropNames():
                if (
                    not (match := re.match(r"^logK \((.*)\)$", prop))
                    or (log_k := _opt_float(mol.GetProp(prop))) is None
                ):
                    continue
                raw_solv = match.group(1)
                canon = normalize_solvent_name(raw_solv)
                try:
                    eps = get_solvent_dielectric(canon)
                except KeyError:
                    eps = get_solvent_properties(canon).dielectric_constant
                entries.append(
                    SolvationBenchmarkEntry(
                        solute_id=sid,
                        solute_name=sname,
                        solvent_name=canon,
                        solvent_dielectric=eps,
                        expt_dG_solv=-RT_LN10_KCAL_MOL * log_k,
                        smiles=smiles,
                        formula=formula,
                        charge=charge if charge is not None else 0.0,
                        properties={
                            "raw_solvent": raw_solv,
                            "log_k": log_k,
                            "mean_polarizability": _sdf_prop(mol, "mean polarizability"),
                            "dipole_moment": _sdf_prop(mol, "dipole moment"),
                        },
                    )
                )
        return entries

    def load_solutes(self, entries: Sequence[SolvationBenchmarkEntry]) -> Dict[str, Dict[str, Any]]:
        return {
            (sid := _sdf_prop(m, "_Name") or f"solvatum_{i}"): {
                "id": sid,
                "name": _sdf_prop(m, "Name") or sid,
                "smiles": _sdf_prop(m, "SMILES", ""),
                "formula": _sdf_prop(m, "Molecular Formula", ""),
                "num_atoms": m.GetNumAtoms(),
            }
            for i, m in enumerate(self._load_sdf())
        }

    def material_identifier(self, solute_id: str) -> str:
        if (mol := self._find_mol(solute_id)) is None:
            return solute_id
        raw_name = _sdf_prop(mol, "Name") or solute_id
        return f"solvatum_{_sdf_prop(mol, '_Name') or solute_id}_{_slug(raw_name).lower()}"

    def find_material_file(self, solute_id: str) -> Optional[Path]:
        mat_id = self.material_identifier(solute_id)
        td = self.repo_root / "data" / "test_data"
        return next(
            (
                p
                for p in (td / f"{mat_id}.mol2", td / f"{solute_id}.mol2", td / "solvatum" / f"{solute_id}.mol2")
                if p.exists()
            ),
            None,
        )

    def get_rdkit_mol(self, solute_id: str) -> Optional[Any]:
        return self._find_mol(solute_id)

    def export_mol2_files(
        self, dest_dir: Path, solutes: Dict[str, Dict[str, Any]], max_molecules: Optional[int]
    ) -> int:
        mols = self._load_sdf()[:max_molecules]
        for idx, mol in enumerate(mols):
            sid, name = (
                (_sdf_prop(mol, "_Name") or f"solvatum_{idx}"),
                (_sdf_prop(mol, "Name") or _sdf_prop(mol, "_Name") or f"solvatum_{idx}"),
            )
            if not (out_path := dest_dir / f"solvatum_{sid}_{_slug(name).lower()}.mol2").exists():
                atomic_write_text(out_path, rdkit_mol_to_tripos_mol2(mol, name))
        return len(mols)


def _match_alias(keys: Dict[str, Any], aliases: Sequence[str]) -> Optional[Any]:
    lower_map = {str(k).lower().strip(): v for k, v in keys.items() if k is not None}
    return next((v for a in aliases if (v := lower_map.get(a.lower())) is not None and str(v).strip() != ""), None)


def _opt_float(val: Any) -> Optional[float]:
    try:
        return float(val) if val is not None else None
    except (ValueError, TypeError):
        return None


class GenericFileAdapter(_BoundAdapter):
    """Format adapter for arbitrary .sdf, .csv, .tsv, .jsonl, and .json chemical datasets."""

    def __init__(
        self, default_solvent: str = "WATER", db_path: Optional[Path] = None, repo_root: Optional[Path] = None
    ) -> None:
        super().__init__(db_path, repo_root)
        self.default_solvent = default_solvent
        self._mols_by_id: Dict[str, Any] = {}
        self._sdf_loaded = False

    def _record_to_entry(
        self,
        rec: Dict[str, Any],
        idx: int,
        default_prefix: str,
        *,
        smiles_fallback: Optional[str] = None,
        formula: Optional[str] = None,
        charge_fallback: float = 0.0,
    ) -> SolvationBenchmarkEntry:
        sid = (
            str(v).strip()
            if (v := _match_alias(rec, _FIELD_ALIASES["solute_id"])) is not None
            else f"{default_prefix}_{idx + 1}"
        )
        sname_v, smi_v, solv_v = (
            _match_alias(rec, _FIELD_ALIASES["solute_name"]),
            _match_alias(rec, _FIELD_ALIASES["smiles"]),
            _match_alias(rec, _FIELD_ALIASES["solvent"]),
        )
        solv = normalize_solvent_name(str(solv_v) if solv_v is not None else self.default_solvent)
        diel, expt_raw = (
            _opt_float(_match_alias(rec, _FIELD_ALIASES["dielectric"])),
            _match_alias(rec, _FIELD_ALIASES["expt_dg"]),
        )
        if expt_raw is not None and (expt_dG := _opt_float(expt_raw)) is None:
            raise ValueError(f"Non-numeric expt_dG value {expt_raw!r} for solute '{sid}'.")
        charge = _opt_float(_match_alias(rec, _FIELD_ALIASES["charge"]))
        return SolvationBenchmarkEntry(
            solute_id=sid,
            solute_name=str(sname_v).strip() if sname_v is not None else sid,
            solvent_name=solv,
            solvent_dielectric=diel if diel is not None else get_solvent_dielectric(solv),
            expt_dG_solv=expt_dG if expt_raw is not None else 0.0,
            expt_uncertainty=_opt_float(_match_alias(rec, _FIELD_ALIASES["uncertainty"])),
            calc_dG_solv=_opt_float(_match_alias(rec, _FIELD_ALIASES["calc_dg"])),
            smiles=str(smi_v).strip() if smi_v else smiles_fallback,
            formula=formula,
            charge=charge if charge is not None else charge_fallback,
            properties={str(k): v for k, v in rec.items() if k is not None},
        )

    def _load_sdf(self) -> List[SolvationBenchmarkEntry]:
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula

        entries: List[SolvationBenchmarkEntry] = []
        for idx, mol in enumerate(Chem.SDMolSupplier(str(self.db_path), removeHs=False)):
            if mol is None:
                continue
            props = {k: mol.GetProp(k) for k in mol.GetPropNames()}
            if mol.HasProp("_Name"):
                props["_name"] = mol.GetProp("_Name")
            smi = formula = None
            try:
                smi, formula = Chem.MolToSmiles(Chem.RemoveHs(mol)), CalcMolFormula(mol)
            except Exception as exc:
                logger.debug("RDKit metadata extraction failed on SDF record %d: %s", idx, exc)
            entry = self._record_to_entry(
                props,
                idx,
                "mol",
                smiles_fallback=smi,
                formula=formula,
                charge_fallback=float(Chem.GetFormalCharge(mol)),
            )
            entries.append(entry)
            self._mols_by_id[entry.solute_id] = mol
        self._sdf_loaded = True
        return entries

    def _load_delimited(self, delimiter: Optional[str] = None) -> List[SolvationBenchmarkEntry]:
        with open(self.db_path, "r", encoding="utf-8", errors="replace") as f:
            if delimiter is None:
                sample = f.read(4096)
                f.seek(0)
                try:
                    delimiter = (
                        "\t"
                        if ("\t" in sample and "," not in sample)
                        else ("," if "," in sample else csv.Sniffer().sniff(sample).delimiter)
                    )
                except csv.Error:
                    delimiter = ","
            return [
                self._record_to_entry(dict(r), i, "row")
                for i, r in enumerate(csv.DictReader(f, delimiter=delimiter))
                if r and any(v is not None and str(v).strip() for v in r.values())
            ]

    def _load_json(self) -> List[SolvationBenchmarkEntry]:
        content = self.db_path.read_text(encoding="utf-8", errors="replace").strip()
        raw = (
            json.loads(content)
            if content.startswith("[")
            else [json.loads(ln) for ln in content.splitlines() if ln.strip()]
        )
        return [self._record_to_entry(rec, i, "item") for i, rec in enumerate(raw) if isinstance(rec, dict)]

    def load_entries(self) -> List[SolvationBenchmarkEntry]:
        if not self.db_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.db_path}")
        s = self.db_path.suffix.lower()
        if s in (".sdf", ".sd", ".csv", ".tsv", ".tab", ".txt", ".jsonl", ".json"):
            return (
                self._load_sdf()
                if s in (".sdf", ".sd")
                else (self._load_json() if s in (".json", ".jsonl") else self._load_delimited())
            )
        first = self.db_path.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0].strip()
        return (
            self._load_json() if first.startswith(("{", "[")) else self._load_delimited("\t" if "\t" in first else ",")
        )

    def find_material_file(self, solute_id: str) -> Optional[Path]:
        return next(
            (
                p
                for p in (
                    self.repo_root / "data" / "test_data" / f"{solute_id}.mol2",
                    self.db_path.parent / f"{solute_id}.mol2",
                    self.db_path.parent / "mol2" / f"{solute_id}.mol2",
                    self.db_path.parent / "mol2files" / f"{solute_id}.mol2",
                )
                if p.exists()
            ),
            None,
        )

    def get_rdkit_mol(self, solute_id: str) -> Optional[Any]:
        if not self._sdf_loaded and self.db_path.suffix.lower() in (".sdf", ".sd") and self.db_path.exists():
            self._load_sdf()
        return self._mols_by_id.get(solute_id)

    def export_mol2_files(
        self, dest_dir: Path, solutes: Dict[str, Dict[str, Any]], max_molecules: Optional[int]
    ) -> int:
        count = 0
        for sid in list(solutes.keys())[:max_molecules]:
            out_path = dest_dir / f"{_slug(sid, 'mol')}.mol2"
            if out_path.exists():
                count += 1
                continue
            if (mol := self.get_rdkit_mol(sid)) is None and (
                mol := _mol_from_smiles(solutes[sid].get("smiles"))
            ) is not None:
                self._mols_by_id[sid] = mol
            if mol is not None:
                try:
                    atomic_write_text(out_path, rdkit_mol_to_tripos_mol2(_ensure_3d_mol(mol), solutes[sid]["name"]))
                    count += 1
                except Exception as exc:
                    logger.warning("Failed to generate .mol2 for %s: %s", sid, exc)
        return count


class SolvationDataset:
    """Deep unified solvation dataset loader delegating format specifics to a DatasetFormatAdapter."""

    def __init__(
        self, name: str, db_path: Path, adapter: DatasetFormatAdapter, repo_root: Optional[Path] = None
    ) -> None:
        self.name, self.db_path, self.adapter, self.repo_root = (
            name.lower(),
            Path(db_path),
            adapter,
            repo_root or Path.cwd(),
        )
        self.adapter.bind(self.db_path, self.repo_root)
        self._entries: Optional[List[SolvationBenchmarkEntry]] = None
        self._solutes: Optional[Dict[str, Dict[str, Any]]] = None

    def load_entries(self) -> List[SolvationBenchmarkEntry]:
        if self._entries is None:
            self._entries = self.adapter.load_entries()
        return self._entries

    def get_unique_solutes(self) -> Dict[str, Dict[str, Any]]:
        if self._solutes is None:
            self._solutes = self.adapter.load_solutes(self.load_entries())
        return self._solutes

    def get_unique_solvents(self) -> List[str]:
        return sorted({e.solvent_name for e in self.load_entries()})

    def find_material_file(self, solute_id: str) -> Optional[Path]:
        return self.adapter.find_material_file(solute_id)

    def get_material(self, solute_id: str) -> Optional[Material]:
        mat_id = self.adapter.material_identifier(solute_id)
        if (file_path := self.adapter.find_material_file(solute_id)) is not None:
            return MaterialLoader.from_mol2_file(file_path, identifier=mat_id)
        if (mol := self.adapter.get_rdkit_mol(solute_id)) is not None:
            if mol.GetNumConformers() > 0:
                return MaterialLoader.from_mol2_string(
                    rdkit_mol_to_tripos_mol2(mol, mol.GetProp("Name") if mol.HasProp("Name") else solute_id),
                    identifier=mat_id,
                )
            return MaterialLoader.from_rdkit_mol(mol, identifier=mat_id)
        matched = next((e for e in self.load_entries() if e.solute_id == solute_id and e.smiles), None)
        return (
            MaterialLoader.from_rdkit_mol(m, identifier=mat_id)
            if matched and (m := _mol_from_smiles(matched.smiles)) is not None
            else None
        )

    def populate_test_data(self, dest_dir: Path, max_molecules: Optional[int] = None) -> int:
        dest_dir.mkdir(parents=True, exist_ok=True)
        return self.adapter.export_mol2_files(dest_dir, self.get_unique_solutes(), max_molecules)


def get_benchmark_dataset(
    dataset_name: str,
    db_path: Optional[Path | str] = None,
    repo_root: Optional[Path] = None,
    default_solvent: str = "WATER",
) -> SolvationDataset:
    """Factory returning a unified SolvationDataset configured with the appropriate format adapter."""
    root = repo_root or Path.cwd()
    d_path = Path(db_path) if db_path else None
    name_clean = dataset_name.lower().strip()
    if name_clean in ("solvatum", "solv@tum", "multi_solvent"):
        return SolvationDataset("solvatum", d_path or resolve_solvatum_sdf(repo_root), SolvatumAdapter(), root)
    if name_clean in ("freesolv", "aqueous", "default"):
        return SolvationDataset("freesolv", d_path or resolve_freesolv_db(repo_root), FreeSolvAdapter(), root)
    target = d_path or Path(dataset_name)
    if not target.is_absolute():
        target = (
            (root / target)
            if (root / target).exists()
            else (Path(dataset_name).resolve() if Path(dataset_name).exists() else target)
        )
    if target.exists():
        resolved = target.resolve()
        return SolvationDataset(resolved.stem, resolved, GenericFileAdapter(default_solvent=default_solvent), root)
    raise ValueError(
        f"Unknown benchmark dataset: '{dataset_name}'. Must be 'freesolv', 'solvatum', or a path to a valid .sdf, .csv, .tsv, .json, or .jsonl file."
    )
