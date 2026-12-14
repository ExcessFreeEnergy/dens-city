"""
Combinatorial Molecular Library Generator.
Combines combinatorial 2D graph enumeration with multi-core 3D conformer embedding,
Gasteiger charge assignment, and parallel Tripos .mol2 export.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

from dens_city.runtime_helpers import atomic_write_text
from dens_city.utils.mol2 import format_mol2


def _expand_atomtypes() -> Dict[str, Tuple[float, float, float, int, str]]:
    db: Dict[str, Tuple[float, float, float, int, str]] = {
        "c": (1.9080, 0.0860, 12.01, 6, "sp2 C carbonyl group"),
        "c1": (1.9080, 0.2100, 12.01, 6, "sp C alkyne / nitrile / TraPPE CO2"),
        "c2": (1.9080, 0.0860, 12.01, 6, "sp2 C aliphatic alkene"),
        "c3": (1.9080, 0.1094, 12.01, 6, "sp3 C aliphatic alkane"),
        "ca": (1.9080, 0.0860, 12.01, 6, "sp2 C aromatic ring"),
        "cg": (1.9080, 0.2100, 12.01, 6, "sp C in alkyne"),
        "cp": (1.9080, 0.0860, 12.01, 6, "sp2 aromatic bridgehead C"),
        "cx": (1.9080, 0.0860, 12.01, 6, "sp3 C in 3-membered ring"),
        "cy": (1.9080, 0.0860, 12.01, 6, "sp3 C in 4-membered ring"),
        "h1": (1.3870, 0.0157, 1.008, 1, "H bonded to aliphatic C with 1 EWG"),
        "h2": (1.2870, 0.0157, 1.008, 1, "H bonded to aliphatic C with 2 EWG"),
        "h3": (1.1870, 0.0157, 1.008, 1, "H bonded to aliphatic C with 3 EWG"),
        "h4": (1.4090, 0.0150, 1.008, 1, "H bonded to aromatic C with 1 EWG"),
        "h5": (1.3590, 0.0150, 1.008, 1, "H bonded to aromatic C with 2 EWG"),
        "ha": (1.4590, 0.0150, 1.008, 1, "H bonded to aromatic C / H2"),
        "hc": (1.4870, 0.0157, 1.008, 1, "H bonded to aliphatic C without EWG"),
        "hn": (0.6000, 0.0157, 1.008, 1, "H bonded to nitrogen"),
        "ho": (0.0000, 0.0000, 1.008, 1, "Hydroxyl H bonded to oxygen"),
        "hs": (0.6000, 0.0157, 1.008, 1, "H bonded to sulfur"),
        "hw": (0.0000, 0.0000, 1.008, 1, "SPC/E & TIP3P Water Hydrogen"),
        "o": (1.6612, 0.2100, 16.00, 8, "Carbonyl / TraPPE oxygen"),
        "oh": (1.7210, 0.2104, 16.00, 8, "Hydroxyl oxygen in alcohols"),
        "os": (1.6837, 0.1700, 16.00, 8, "Ether / ester / sulfate oxygen"),
        "ow": (1.7766, 0.1553, 16.00, 8, "SPC/E Water Oxygen"),
        "f": (1.7500, 0.0610, 19.00, 9, "Fluorine in fluorocarbons & HF"),
        "cl": (1.9480, 0.2650, 35.45, 17, "Chlorine bonded to carbon"),
        "br": (2.0200, 0.4200, 79.90, 35, "Bromine bonded to carbon"),
        "i": (2.1500, 0.5000, 126.90, 53, "Iodine bonded to carbon"),
        "p5": (2.1000, 0.2000, 30.97, 15, "Phosphorus in phosphates"),
        "Na": (1.8680, 0.0028, 22.99, 11, "Sodium cation Na+"),
        "Cl": (2.4700, 0.1000, 35.45, 17, "Chloride anion Cl-"),
        "Ca": (1.7130, 0.4590, 40.08, 20, "Calcium divalent cation Ca2+"),
        "Col": (8.4180, 0.0000, 1000.0, 0, "Large Colloidal Hard Sphere"),
    }
    for k in ("cc", "cd", "ce", "cf"):
        db[k] = (1.9080, 0.0860, 12.01, 6, "sp2 C in 5-membered aromatic ring")
    for k, desc in (
        ("n", "sp2 nitrogen in amides"),
        ("n1", "sp nitrogen in nitriles / TraPPE N2"),
        ("n2", "sp2 nitrogen in imines"),
        ("n3", "sp3 nitrogen in amines / ammonia"),
        ("na", "sp2 nitrogen in aromatic rings"),
        ("nb", "sp2 nitrogen in aromatic rings"),
        ("nc", "sp2 nitrogen in 5-membered aromatic rings"),
        ("nd", "sp2 nitrogen in 5-membered aromatic rings"),
        ("nh", "Amine nitrogen"),
        ("no", "Nitro group nitrogen"),
    ):
        db[k] = (1.8240, 0.1700, 14.01, 7, desc)
    for k, desc in (
        ("s", "sp2 Sulfur"),
        ("s4", "Hypervalent Sulfur (IV)"),
        ("s6", "Hypervalent Sulfur (VI) in SF6 / SDS"),
        ("sh", "Thiol Sulfur in -SH"),
        ("ss", "Disulfide Sulfur"),
        ("sy", "Sulfur in sulfoxides"),
    ):
        db[k] = (2.0000, 0.2500, 32.06, 16, desc)
    for sym, r_min, eps, mass, z, label in (
        ("He", 1.4311, 0.0203, 4.0026, 2, "Helium"),
        ("Ne", 1.5827, 0.0652, 20.180, 10, "Neon"),
        ("Ar", 1.9109, 0.2380, 39.948, 18, "Argon"),
        ("Kr", 2.0485, 0.3398, 83.798, 36, "Krypton"),
        ("Xe", 2.3010, 0.4392, 131.29, 54, "Xenon"),
        ("Rn", 2.4413, 0.5962, 222.00, 86, "Radon"),
    ):
        db[sym] = db[sym.lower()] = (r_min, eps, mass, z, f"Monoatomic {label} LJ")
    return db


ATOMTYPES_DB: Dict[str, Tuple[float, float, float, int, str]] = _expand_atomtypes()
_SIMPLE_ELEMENT_TYPES = {9: "f", 17: "cl", 35: "br", 53: "i", 15: "p5"}
_H_NEIGHBOR_TYPES = {8: "ho", 7: "hn", 16: "hs"}


def compute_sigma(r_min_half_A: float) -> Tuple[float, float]:
    if r_min_half_A == 0.0:
        return 0.0, 0.0
    sigma_A = 2.0 * r_min_half_A / (2.0 ** (1.0 / 6.0))
    return sigma_A, sigma_A / 10.0


def compute_epsilon(eps_kcal: float) -> Tuple[float, float]:
    return eps_kcal * 4.184, (eps_kcal * 4184.0) / 8.314462618


def generate_forcefield_database(dest_dir: Path) -> None:
    """Generates forcefield_parameters.json, forcefield_parameters.csv, and gaff.dat."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    json_data: Dict[str, Any] = {}
    csv_lines = [
        "atom_type,atomic_number,mass_amu,r_min_half_A,sigma_A,sigma_nm,epsilon_kcal_mol,epsilon_kj_mol,epsilon_K,description"
    ]
    gaff_mass = ["AMBER General Amber Force Field (GAFF) & Extended dens-city Parameters", "MOD4", "MASS"]
    gaff_nonbon = ["", "NONBON"]

    for atype, (r_min, eps_kcal, mass, at_num, desc) in sorted(ATOMTYPES_DB.items()):
        sig_A, sig_nm = compute_sigma(r_min)
        eps_kj, eps_K = compute_epsilon(eps_kcal)
        gaff_mass.append(f"{atype:<6} {mass:>7.3f}        0.878               {desc}")
        gaff_nonbon.append(
            f"  {atype:<6} {r_min:>10.4f} {eps_kcal:>10.4f}             {desc} (sigma={sig_A:.4f}A, eps={eps_K:.1f}K)"
        )
        csv_lines.append(
            f'{atype},{at_num},{mass},{r_min:.4f},{sig_A:.5f},{sig_nm:.6f},{eps_kcal:.5f},{eps_kj:.5f},{eps_K:.2f},"{desc}"'
        )
        json_data[atype] = {
            "atom_type": atype,
            "atomic_number": at_num,
            "mass_amu": mass,
            "r_min_half_angstrom": r_min,
            "sigma_angstrom": round(sig_A, 5),
            "sigma_nm": round(sig_nm, 6),
            "epsilon_kcal_mol": round(eps_kcal, 5),
            "epsilon_kj_mol": round(eps_kj, 5),
            "epsilon_kelvin": round(eps_K, 2),
            "description": desc,
        }

    atomic_write_text(dest_dir / "forcefield_parameters.json", json.dumps(json_data, indent=2))
    atomic_write_text(dest_dir / "forcefield_parameters.csv", "\n".join(csv_lines))
    atomic_write_text(dest_dir / "gaff.dat", "\n".join([*gaff_mass, *gaff_nonbon, ""]))


def load_spec(yaml_path: str | Path) -> dict:
    """Loads and sanitizes an arbitrary YAML molecular specification file."""
    p = Path(yaml_path)
    if not p.exists():
        raise FileNotFoundError(f"Specification YAML file not found: {p}")
    content = p.read_text(encoding="utf-8")
    try:
        return yaml.safe_load(content)
    except yaml.scanner.ScannerError:
        return yaml.safe_load(re.sub(r"\"([^\"]*)\"", lambda m: '"' + m.group(1).replace("\\", "\\\\") + '"', content))


def parse_smiles_or_smarts(s: str) -> Optional[Chem.Mol]:
    """Parses a SMILES or SMARTS string into a sanitized RDKit Mol object."""
    mol = Chem.MolFromSmiles(s) or Chem.MolFromSmarts(s)
    if mol is not None:
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
    return mol


def connect_fragments(core_mol: Chem.Mol, sub_mol: Chem.Mol) -> Optional[Chem.Mol]:
    """Connects core_mol and sub_mol by replacing one dummy atom in each with a bond."""
    try:
        core_dummies = [a for a in core_mol.GetAtoms() if a.GetAtomicNum() == 0]
        sub_dummies = [a for a in sub_mol.GetAtoms() if a.GetAtomicNum() == 0]
        if not core_dummies or not sub_dummies:
            return core_mol
        core_dummy, sub_dummy = core_dummies[0], sub_dummies[0]
        core_nbrs, sub_nbrs = core_dummy.GetNeighbors(), sub_dummy.GetNeighbors()
        if not core_nbrs:
            rw = Chem.RWMol(core_mol)
            rw.RemoveAtom(core_dummy.GetIdx())
        elif not sub_nbrs or (len(sub_nbrs) == 1 and sub_nbrs[0].GetAtomicNum() == 1):
            rw = Chem.RWMol(core_mol)
            nbr = rw.GetAtomWithIdx(core_nbrs[0].GetIdx())
            nbr.SetNumExplicitHs(nbr.GetNumExplicitHs() + 1)
            rw.RemoveAtom(core_dummy.GetIdx())
        else:
            rw = Chem.RWMol(Chem.CombineMols(core_mol, sub_mol))
            offset = core_mol.GetNumAtoms()
            rw.AddBond(core_nbrs[0].GetIdx(), offset + sub_nbrs[0].GetIdx(), Chem.BondType.SINGLE)
            for idx in sorted([core_dummy.GetIdx(), offset + sub_dummy.GetIdx()], reverse=True):
                rw.RemoveAtom(idx)
        res = rw.GetMol()
        Chem.SanitizeMol(res)
        return res
    except Exception:
        return None


def substitute_ch_with_radical(mol: Chem.Mol, rad_mol: Chem.Mol, rng: random.Random) -> Optional[Chem.Mol]:
    """Substitutes one aliphatic C-H bond in mol with a monovalent radical."""
    try:
        eligible = [
            a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetAtomicNum() == 6 and not a.GetIsAromatic() and a.GetTotalNumHs() > 0
        ]
        if not eligible:
            return mol
        rw = Chem.RWMol(mol)
        rw.AddBond(rng.choice(eligible), rw.AddAtom(Chem.Atom(0)), Chem.BondType.SINGLE)
        return connect_fragments(rw.GetMol(), rad_mol)
    except Exception:
        return None


def _is_single_arm(m: Optional[Chem.Mol]) -> bool:
    return m is not None and sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0) == 1


def build_substituent_arms(
    spec: dict,
    max_arms: int = 500,
    seed: int = 42,
) -> Tuple[List[Tuple[str, Chem.Mol, int]], List[Tuple[str, Chem.Mol]]]:
    """Parses scaffolds and building blocks into core scaffolds and single-attachment arms."""
    rng = random.Random(seed)
    caps, linkers = [], []
    for items in spec.get("building_blocks", {}).values():
        for item in items:
            if (mol := parse_smiles_or_smarts(item["smiles"])) is not None:
                (caps if sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 0) <= 1 else linkers).append(
                    (item["id"], mol)
                )

    scaffolds: List[Tuple[str, Chem.Mol, int]] = []
    for s in spec.get("scaffolds", []):
        if (mol := parse_smiles_or_smarts(s["smarts"])) is not None:
            num_att = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 0)
            if num_att == 1:
                caps.append((s["id"], mol))
            scaffolds.append((s["id"], mol, num_att))

    arms = list(caps)
    if linkers:
        for lid, lmol in linkers:
            for cid, cmol in caps:
                if len(arms) >= max_arms:
                    return scaffolds, arms
                if _is_single_arm(arm := connect_fragments(lmol, cmol)):
                    arms.append((f"{lid}_{cid}", arm))
        for l1_id, l1_mol in linkers:
            for l2_id, l2_mol in linkers:
                for cid, cmol in caps:
                    if len(arms) >= max_arms:
                        return scaffolds, arms
                    if (inter := connect_fragments(l2_mol, cmol)) and _is_single_arm(
                        arm := connect_fragments(l1_mol, inter)
                    ):
                        arms.append((f"{l1_id}_{l2_id}_{cid}", arm))
    elif base_rads := [cmol for cid, cmol in caps if cid not in ("hydrogen", "hydrogen_cap")]:
        for _ in range(2):
            for cid, cmol in list(arms):
                for r_mol in base_rads:
                    if len(arms) >= max_arms:
                        return scaffolds, arms
                    if _is_single_arm(arm := substitute_ch_with_radical(cmol, r_mol, rng)):
                        arms.append((f"{cid}_sub", arm))
    return scaffolds, arms


def _passes_tensor_limits(mol: Chem.Mol, limits: dict, allowed_z: Set[int]) -> bool:
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        return False
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return False
    total_sites = mol.GetNumAtoms() + sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    if total_sites > limits.get("max_sites", 128) or Descriptors.MolWt(mol) > limits.get(
        "max_molecular_weight", 1000.0
    ):
        return False
    if any(a.GetAtomicNum() not in allowed_z for a in mol.GetAtoms()):
        return False
    min_f, max_f = limits.get("min_fluorine_count", 0), limits.get("max_fluorine_count", 100)
    if (min_f > 0 or max_f < 100) and not (min_f <= sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9) <= max_f):
        return False
    min_rings, max_rings = limits.get("min_aromatic_rings", 0), limits.get("max_aromatic_rings", 100)
    if min_rings > 0 or max_rings < 100:
        ar_rings = sum(
            1 for r in mol.GetRingInfo().AtomRings() if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)
        )
        if not (min_rings <= ar_rings <= max_rings):
            return False
    min_rot, max_rot = limits.get("min_rotatable_bonds", 0), limits.get("max_rotatable_bonds", 100)
    return not (
        (min_rot > 0 or max_rot < 100) and not (min_rot <= rdMolDescriptors.CalcNumRotatableBonds(mol) <= max_rot)
    )


def generate_library(
    spec: dict,
    target_count: Optional[int] = None,
    seed: int = 42,
    verbose: bool = True,
) -> List[Chem.Mol]:
    """Combinatorially generates unique 2D molecules matching all tensor limits and assembly rules."""
    gen_spec = spec.get("generation_spec", {})
    target_count = gen_spec.get("target_molecules", 50000) if target_count is None else target_count
    actual_seed = gen_spec.get("random_seed", seed)
    rng = random.Random(actual_seed)

    scaffolds, all_arms = build_substituent_arms(spec, max_arms=600, seed=actual_seed)
    if not scaffolds:
        raise ValueError(f"No valid scaffolds found in specification: {spec.get('group_name')}")

    limits = spec.get("tensor_limits", {})
    allowed_z = set(limits.get("allowed_atomic_numbers", list(range(1, 100))))
    arms = [
        (aid, amol)
        for aid, amol in all_arms
        if Descriptors.MolWt(amol) <= limits.get("max_molecular_weight", 1000.0) * 0.6
    ] or all_arms
    valid_scaffolds = [s for s in scaffolds if s[2] > 0] or scaffolds
    weights = [max(1, s[2] ** 2) for s in valid_scaffolds]
    unique_smiles: Set[str] = set()
    generated_mols: List[Chem.Mol] = []
    t0 = time.perf_counter()

    for _ in range(max(target_count * 150, 100000)):
        if len(generated_mols) >= target_count:
            break
        _, s_mol, num_att = rng.choices(valid_scaffolds, weights=weights, k=1)[0]
        curr = Chem.Mol(s_mol)
        for _ in range(num_att):
            curr = connect_fragments(curr, rng.choice(arms)[1])
            if curr is None:
                break
        if curr is None:
            continue
        if rng.random() < 0.25 and not any(a.GetIsAromatic() for a in curr.GetAtoms()):
            curr = substitute_ch_with_radical(curr, rng.choice(arms)[1], rng) or curr
        if not _passes_tensor_limits(curr, limits, allowed_z):
            continue
        smi = Chem.MolToSmiles(curr, canonical=True)
        if smi not in unique_smiles and (clean_mol := Chem.MolFromSmiles(smi)) is not None:
            unique_smiles.add(smi)
            generated_mols.append(clean_mol)

    if verbose:
        dt = time.perf_counter() - t0
        print(
            f"[+] 2D Generation Complete: {len(generated_mols):,} molecules in {dt:.2f}s ({len(generated_mols) / max(1e-4, dt):.1f} mol/s)."
        )
    return generated_mols


def assign_atom_type(atom: Chem.Atom) -> str:
    """Assigns standard GAFF / Tripos atom types based on element, hybridization, and bonding."""
    z = atom.GetAtomicNum()
    if z in _SIMPLE_ELEMENT_TYPES:
        return _SIMPLE_ELEMENT_TYPES[z]
    if z == 6:
        if atom.GetIsAromatic():
            return "ca"
        hyb = str(atom.GetHybridization())
        if "SP3" in hyb:
            return "c3"
        if "SP2" in hyb:
            return (
                "c"
                if any(
                    b.GetOtherAtom(atom).GetAtomicNum() == 8 and b.GetBondType() == Chem.BondType.DOUBLE
                    for b in atom.GetBonds()
                )
                else "c2"
            )
        return "c1" if "SP" in hyb else "c3"
    if z == 1:
        nbrs = atom.GetNeighbors()
        if not nbrs:
            return "hc"
        nz = nbrs[0].GetAtomicNum()
        return _H_NEIGHBOR_TYPES.get(nz, ("ha" if nbrs[0].GetIsAromatic() else "hc") if nz == 6 else "hc")
    if z == 7:
        if atom.GetIsAromatic():
            return "na"
        hyb = atom.GetHybridization()
        return (
            "n1"
            if hyb == Chem.rdchem.HybridizationType.SP
            else ("n" if hyb == Chem.rdchem.HybridizationType.SP2 else "n3")
        )
    if z == 8:
        if any(b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds()):
            return "o"
        return "oh" if any(nbr.GetAtomicNum() == 1 for nbr in atom.GetNeighbors()) else "os"
    if z == 16:
        return "ss" if atom.GetIsAromatic() else "s"
    return atom.GetSymbol()


def _embed_single_mol(mol: Chem.Mol, num_conformations: int = 1, seed: int = 42) -> Tuple[Chem.Mol, bool]:
    mol_h = Chem.AddHs(mol)
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_conformations, randomSeed=seed))
    if not cids:
        cids = list(
            AllChem.EmbedMultipleConfs(mol_h, numConfs=num_conformations, useRandomCoords=True, randomSeed=seed)
        )
        if cids:
            try:
                AllChem.UFFOptimizeMolecule(mol_h, maxIters=100)
            except Exception:
                pass
    if not cids:
        AllChem.Compute2DCoords(mol_h)
    try:
        AllChem.ComputeGasteigerCharges(mol_h)
    except Exception:
        pass
    return mol_h, bool(cids)


def format_tripos_mol2(mol_3d: Chem.Mol, mol_name: str, comment: str = "") -> str:
    """Formats a 3D RDKit Mol object into a full Tripos .mol2 structure string."""
    conf = mol_3d.GetConformer(0) if mol_3d.GetNumConformers() > 0 else None
    atoms, bonds = [], []
    for i, a in enumerate(mol_3d.GetAtoms(), 1):
        pos = conf.GetAtomPosition(i - 1) if conf is not None else None
        x, y, z = (pos.x, pos.y, pos.z) if pos is not None else (0.0, 0.0, 0.0)
        try:
            q = float(a.GetProp("_GasteigerCharge"))
            q = 0.0 if (math.isnan(q) or math.isinf(q) or abs(q) > 10.0) else q
        except Exception:
            q = 0.0
        atoms.append((f"{a.GetSymbol()}{i}", x, y, z, assign_atom_type(a), q))
    for b in mol_3d.GetBonds():
        bt = (
            "ar"
            if b.GetIsAromatic()
            else (
                "2"
                if b.GetBondType() == Chem.BondType.DOUBLE
                else ("3" if b.GetBondType() == Chem.BondType.TRIPLE else "1")
            )
        )
        bonds.append((b.GetBeginAtomIdx() + 1, b.GetEndAtomIdx() + 1, bt))
    return format_mol2(mol_name, atoms, bonds, comment or "Generated by dens-city Molecular Library Generator")


def _build_manifest_entry(idx: int, mol_name: str, mol_h: Chem.Mol, smi: str) -> Dict[str, Any]:
    return {
        "id": idx,
        "name": mol_name,
        "file": f"{mol_name}.mol2",
        "smiles": smi,
        "formula": rdMolDescriptors.CalcMolFormula(mol_h),
        "molecular_weight": round(Descriptors.MolWt(mol_h), 3),
        "num_sites": mol_h.GetNumAtoms(),
    }


def _write_library_manifest(
    out_p: Path, spec: dict, entries: List[Dict[str, Any]], extra: Optional[Dict[str, Any]] = None
) -> Path:
    generate_forcefield_database(out_p)
    mw_list, sites_list = [e["molecular_weight"] for e in entries], [e["num_sites"] for e in entries]
    manifest_data: Dict[str, Any] = {
        "group_name": spec.get("group_name", "unknown_group"),
        "version": spec.get("version", "1.0.0"),
        "description": spec.get("description", ""),
        "timestamp": datetime.now().isoformat(),
        "total_molecules": len(entries),
        **(extra or {}),
        "statistics": {
            "mean_molecular_weight": round(sum(mw_list) / max(1, len(mw_list)), 2),
            "max_molecular_weight": round(max(mw_list, default=0.0), 2),
            "min_molecular_weight": round(min(mw_list, default=0.0), 2),
            "mean_sites": round(sum(sites_list) / max(1, len(sites_list)), 1),
            "max_sites": max(sites_list, default=0),
            "min_sites": min(sites_list, default=0),
        },
        "molecules": entries,
    }
    manifest_path = out_p / "library_manifest.json"
    atomic_write_text(manifest_path, json.dumps(manifest_data, indent=2))
    return manifest_path


def _single_mol_worker(args_tuple: Tuple[int, str, str, str, Optional[str], int]) -> Dict[str, Any]:
    """Top-level worker for multi-process 3D conformer embedding and Tripos .mol2 export."""
    idx, smi, mol_name, group_name, out_dir_str, seed = args_tuple
    mol = Chem.MolFromSmiles(smi) or Chem.MolFromSmarts(smi)
    if mol is None:
        return {"idx": idx, "name": mol_name, "error": f"Unparseable SMILES/SMARTS: {smi}"}
    mol_h, _ = _embed_single_mol(mol, num_conformations=1, seed=seed + idx)
    if out_dir_str:
        atomic_write_text(
            Path(out_dir_str) / f"{mol_name}.mol2", format_tripos_mol2(mol_h, mol_name, f"Spec: {group_name}")
        )
    return _build_manifest_entry(idx, mol_name, mol_h, smi)


def embed_and_export_parallel(
    mols_2d: List[Chem.Mol],
    spec: dict,
    output_dir: str | Path,
    name_prefix: str = "mol",
    seed: int = 42,
    num_workers: Optional[int] = None,
    skip_write: bool = False,
    verbose: bool = True,
) -> Path:
    """High-performance multi-core 3D embedding, charging, and optional parallel disk export."""
    out_p = Path(output_dir)
    if not skip_write:
        out_p.mkdir(parents=True, exist_ok=True)
    group_name = spec.get("group_name", "unknown_group")
    workers = num_workers or min(16, os.cpu_count() or 4)
    t0 = time.perf_counter()
    tasks_input = [
        (
            idx,
            Chem.MolToSmiles(m, canonical=True),
            f"{name_prefix}_{idx:06d}",
            group_name,
            None if skip_write else str(out_p),
            seed,
        )
        for idx, m in enumerate(mols_2d, 1)
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        payloads = [
            item
            for item in executor.map(
                _single_mol_worker, tasks_input, chunksize=max(1, len(tasks_input) // (workers * 4))
            )
            if "error" not in item
        ]
    t_embed = time.perf_counter() - t0
    rate_embed = len(payloads) / max(1e-4, t_embed)
    if verbose:
        print(
            f"[+] 3D Conformer {'Embedded' if skip_write else 'Exported'}: {len(payloads):,} molecules in {t_embed:.2f}s ({rate_embed:.1f} mol/s)."
        )
    if not skip_write:
        _write_library_manifest(
            out_p,
            spec,
            payloads,
            extra={
                "engine": "dens-city High-Performance Parallel Multi-Core",
                "performance": {
                    "elapsed_time_s": round(t_embed, 3),
                    "throughput_mol_s": round(rate_embed, 1),
                    "workers": workers,
                },
            },
        )
    return out_p


def embed_conformers(
    mols: List[Chem.Mol], num_conformations: int = 1, seed: int = 42, verbose: bool = True
) -> List[Chem.Mol]:
    """Compatibility conformer embedder."""
    t0 = time.perf_counter()
    embedded = [_embed_single_mol(m, num_conformations=num_conformations, seed=seed + i) for i, m in enumerate(mols)]
    mols_3d = [m for m, _ in embedded]
    if verbose:
        print(
            f"[+] 3D Embedding Complete: {sum(1 for _, ok in embedded if ok):,} / {len(mols):,} molecules in {time.perf_counter() - t0:.2f}s."
        )
    return mols_3d


def export_dataset(
    mols_3d: List[Chem.Mol], spec: dict, output_dir: str | Path, name_prefix: str = "mol", verbose: bool = True
) -> Path:
    """Exports 3D molecules into standard Tripos .mol2 files."""
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    comment = f"Spec: {spec.get('group_name')}"
    entries = []
    for idx, mol in enumerate(mols_3d, 1):
        mol_name = f"{name_prefix}_{idx:06d}"
        atomic_write_text(out_p / f"{mol_name}.mol2", format_tripos_mol2(mol, mol_name, comment))
        entries.append(_build_manifest_entry(idx, mol_name, mol, Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True)))
    _write_library_manifest(out_p, spec, entries)
    return out_p


def run_library_generator(
    spec_path: str | Path,
    target_count: Optional[int] = None,
    out_dir: Optional[str | Path] = None,
    workers: Optional[int] = None,
    seed: int = 42,
    skip_3d: bool = False,
    skip_write: bool = False,
) -> int:
    """Entrypoint function to run full combinatorial molecular library generation."""
    spec = load_spec(spec_path)
    group_name = spec.get("group_name", Path(spec_path).stem)
    target = target_count or spec.get("generation_spec", {}).get("target_molecules", 50000)
    destination_dir = out_dir or f"data/{group_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    num_workers = workers or min(16, os.cpu_count() or 4)
    t0 = time.perf_counter()
    mols_2d = generate_library(spec=spec, target_count=target, seed=seed, verbose=True)
    if not mols_2d:
        print("Error: No molecules were generated.", file=sys.stderr)
        return 1
    if not skip_3d:
        embed_and_export_parallel(
            mols_2d=mols_2d,
            spec=spec,
            output_dir=destination_dir,
            name_prefix=f"{group_name[:8]}_mol",
            seed=seed,
            num_workers=num_workers,
            skip_write=skip_write,
            verbose=True,
        )
    dt = time.perf_counter() - t0
    print(
        f"[+] Library Generator finished: {len(mols_2d):,} molecules in {dt:.2f}s ({len(mols_2d) / max(1e-4, dt):.1f} mol/s)"
    )
    return 0
