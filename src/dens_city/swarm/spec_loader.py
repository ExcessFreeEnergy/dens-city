"""
Swarm Specification Loader & 3D Local Fragment Resolver.
Translates macroscopic material requirement YAMLs into C Swarm TargetSpecs and 3D fragment definitions.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)

# 16-Bit Typed Reactive Ports
PORT_NONE = 0x0000
PORT_SILANOL = 0x0001
PORT_ALKOXYSILANE = 0x0002
PORT_ISOCYANATE = 0x0004
PORT_AMINE = 0x0008
PORT_ANHYDRIDE = 0x0010
PORT_CARBOXYL = 0x0020
PORT_HYDROXYL = 0x0040
PORT_EPOXIDE = 0x0080
PORT_THIOL = 0x0100
PORT_VINYL = 0x0200
PORT_GENERIC = 0x8000


def get_port_compatibility_mask_py(port_type: int) -> int:
    """Returns 16-bit bitmask of allowable reacting port types for R01-R18."""
    if port_type == 0 or (port_type & PORT_GENERIC):
        return 0xFFFF
    mask = 0
    if port_type & PORT_SILANOL:
        mask |= PORT_SILANOL | PORT_ALKOXYSILANE | PORT_ISOCYANATE
    if port_type & PORT_ALKOXYSILANE:
        mask |= PORT_SILANOL
    if port_type & PORT_ISOCYANATE:
        mask |= PORT_ISOCYANATE | PORT_AMINE | PORT_HYDROXYL | PORT_SILANOL | PORT_ANHYDRIDE | PORT_CARBOXYL
    if port_type & PORT_AMINE:
        mask |= PORT_ISOCYANATE | PORT_ANHYDRIDE | PORT_CARBOXYL | PORT_EPOXIDE
    if port_type & PORT_ANHYDRIDE:
        mask |= PORT_AMINE | PORT_ISOCYANATE
    if port_type & PORT_CARBOXYL:
        mask |= PORT_AMINE | PORT_ISOCYANATE
    if port_type & PORT_HYDROXYL:
        mask |= PORT_ISOCYANATE
    if port_type & PORT_EPOXIDE:
        mask |= PORT_AMINE
    if port_type & PORT_THIOL:
        mask |= PORT_VINYL
    if port_type & PORT_VINYL:
        mask |= PORT_THIOL | PORT_VINYL
    return mask


def check_port_chemical_compatibility_py(type_a: int, type_b: int) -> bool:
    """Verifies pairwise chemical compatibility between two 16-bit typed reactive ports."""
    if type_a == 0 or type_b == 0:
        return True
    if (type_a & PORT_GENERIC) or (type_b & PORT_GENERIC):
        return True
    compat_a = get_port_compatibility_mask_py(type_a)
    return (compat_a & type_b) != 0


def infer_port_type(mol: Chem.Mol, d_idx: int, name: str = "") -> int:
    """
    Inspects the neighbor chemical environment of a dummy atom (Z=0) in an RDKit Mol
    to infer its 16-bit reactive port type:
    PORT_SILANOL, PORT_ALKOXYSILANE, PORT_ISOCYANATE, PORT_AMINE, PORT_ANHYDRIDE,
    PORT_CARBOXYL, PORT_HYDROXYL, PORT_EPOXIDE, PORT_THIOL, PORT_VINYL.
    """
    d_atom = mol.GetAtomWithIdx(d_idx)
    nbrs = [n for n in d_atom.GetNeighbors() if n.GetAtomicNum() != 0]
    if not nbrs:
        return PORT_GENERIC
    nbr = nbrs[0]
    z = nbr.GetAtomicNum()
    name_lower = name.lower()

    # 1. Silicon-containing ports (Silanol vs Alkoxysilane)
    if z == 14:  # Dummy directly on Si
        if any(term in name_lower for term in ["alkoxy", "btesh", "teos", "tmos", "mtes", "vtes", "silane"]):
            return PORT_ALKOXYSILANE
        return PORT_SILANOL
    elif z == 8:  # Dummy on Oxygen
        # Check if Oxygen is bonded to Silicon
        si_nbrs = [n for n in nbr.GetNeighbors() if n.GetAtomicNum() == 14]
        if si_nbrs:
            si_atom = si_nbrs[0]
            if any(term in name_lower for term in ["alkoxy", "btesh", "teos", "tmos", "mtes", "vtes"]):
                return PORT_ALKOXYSILANE
            has_c_on_si = any(n.GetAtomicNum() == 6 for n in si_atom.GetNeighbors())
            if has_c_on_si:
                return PORT_ALKOXYSILANE
            return PORT_SILANOL

        # Check if Oxygen is in Carboxyl (-C(=O)O[*]) or Anhydride
        c_nbrs = [n for n in nbr.GetNeighbors() if n.GetAtomicNum() == 6]
        if c_nbrs:
            c = c_nbrs[0]
            has_double_o = any(
                o.GetAtomicNum() == 8
                and mol.GetBondBetweenAtoms(c.GetIdx(), o.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
                for o in c.GetNeighbors()
                if o.GetIdx() != nbr.GetIdx()
            )
            if has_double_o:
                # Check for linear anhydride: C(=O)-O-C(=O)
                other_c = [n for n in nbr.GetNeighbors() if n.GetAtomicNum() == 6 and n.GetIdx() != c.GetIdx()]
                if other_c:
                    has_double_o2 = any(
                        o.GetAtomicNum() == 8
                        and mol.GetBondBetweenAtoms(other_c[0].GetIdx(), o.GetIdx()).GetBondType()
                        == Chem.BondType.DOUBLE
                        for o in other_c[0].GetNeighbors()
                    )
                    if has_double_o2:
                        return PORT_ANHYDRIDE
                return PORT_CARBOXYL

        # Otherwise Hydroxyl: Oxygen attached to non-carbonyl carbon or H
        return PORT_HYDROXYL

    # 2. Nitrogen-containing ports
    elif z == 7:
        c_nbrs = [n for n in nbr.GetNeighbors() if n.GetAtomicNum() == 6]
        for c in c_nbrs:
            b = mol.GetBondBetweenAtoms(nbr.GetIdx(), c.GetIdx())
            o_double = any(
                o.GetAtomicNum() == 8
                and mol.GetBondBetweenAtoms(c.GetIdx(), o.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
                for o in c.GetNeighbors()
            )
            if o_double and len(c.GetNeighbors()) <= 2:
                return PORT_ISOCYANATE

        # Check for Cyclic Imide / Anhydride / PIR Isocyanurate:
        carbonyl_count = 0
        for c in c_nbrs:
            if any(
                o.GetAtomicNum() == 8
                and mol.GetBondBetweenAtoms(c.GetIdx(), o.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
                for o in c.GetNeighbors()
            ):
                carbonyl_count += 1
        if carbonyl_count >= 2:
            if "pir" in name_lower or "isocyanurate" in name_lower:
                return PORT_ISOCYANATE
            return PORT_ANHYDRIDE

        return PORT_AMINE

    # 3. Sulfur-containing ports
    elif z == 16:
        return PORT_THIOL

    # 4. Carbon-containing ports
    elif z == 6:
        # Check for Epoxide: 3-membered ring with Oxygen
        Chem.FastFindRings(mol)
        ring_info = mol.GetRingInfo()
        for ring in ring_info.AtomRings():
            if len(ring) == 3 and (nbr.GetIdx() in ring or any(n.GetIdx() in ring for n in nbr.GetNeighbors())):
                if any(mol.GetAtomWithIdx(idx).GetAtomicNum() == 8 for idx in ring):
                    return PORT_EPOXIDE

        # Check for Vinyl: Carbon with double bond to another Carbon (non-aromatic)
        if not nbr.GetIsAromatic():
            for b in nbr.GetBonds():
                if b.GetBondType() == Chem.BondType.DOUBLE:
                    other = b.GetOtherAtom(nbr)
                    if other.GetAtomicNum() == 6 and not other.GetIsAromatic():
                        return PORT_VINYL

        has_double_o = any(
            o.GetAtomicNum() == 8
            and mol.GetBondBetweenAtoms(nbr.GetIdx(), o.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
            for o in nbr.GetNeighbors()
        )
        if has_double_o:
            has_o_nbr = any(
                o.GetAtomicNum() == 8
                for o in nbr.GetNeighbors()
                if mol.GetBondBetweenAtoms(nbr.GetIdx(), o.GetIdx()).GetBondType() == Chem.BondType.SINGLE
            )
            if has_o_nbr:
                return PORT_CARBOXYL
            return PORT_ANHYDRIDE

    return PORT_GENERIC


def query_material_cost_and_safety(name_or_id: str) -> Tuple[float, int]:
    """
    Returns default material unit cost ($/kg) and safety tier (0=GREEN, 1=YELLOW, 2=RED)
    for standalone execution without an external registry.
    """
    _ = name_or_id
    return 50.0, 0


class SwarmSpecLoader:
    """Loads and translates YAML material specifications for the PufferLib RL Swarm."""

    @staticmethod
    def load_yaml(yaml_path: str | Path) -> Dict[str, Any]:
        """Loads and sanitizes an arbitrary YAML molecular specification file."""
        p = Path(yaml_path)
        if not p.exists():
            raise FileNotFoundError(f"Specification YAML file not found: {p}")
        content = p.read_text(encoding="utf-8")
        try:
            data = yaml.safe_load(content)
        except yaml.scanner.ScannerError:
            sanitized = re.sub(r"\"([^\"]*)\"", lambda m: '"' + m.group(1).replace("\\", "\\\\") + '"', content)
            data = yaml.safe_load(sanitized)
        return data

    @classmethod
    def derive_target_spec(cls, spec_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Translates macroscopic YAML target limits into normalized multi-objective reward weights and bounds.
        """
        limits = spec_data.get("tensor_limits", {})
        default_max_mw = float(limits.get("max_molecular_weight", 850.0))

        if "rl_reward_targets" in spec_data:
            targets = spec_data["rl_reward_targets"]
            toughness = float(targets.get("target_toughness", 0.25))
            tensile = float(targets.get("target_tensile", 0.25))
            solvation = float(targets.get("max_solvation_kcal", -3.0))
            max_mw = float(targets.get("max_molecular_weight", default_max_mw))
            min_val = int(targets.get("min_valency", 2))

            # Dynamic Material-Domain SA Calibration:
            if "sa_threshold" in targets:
                sa_thresh = float(targets["sa_threshold"])
                sa_slope = float(targets.get("sa_penalty_slope", 2.0))
            else:
                # 1. Sacrificial H-Bond Resins / Crosslinked Networks (dense polar HBA/HBD networks)
                if toughness >= 0.70 or (min_val >= 4 and float(targets.get("target_lightweight", 0.0)) < 0.50):
                    sa_thresh = 5.5
                    sa_slope = 1.0
                # 2. Fluorinated Battery Electrolytes (high solvation requirement)
                elif solvation <= -5.0:
                    sa_thresh = 5.2
                    sa_slope = 1.5
                # 3. Extended Conjugated OLEDs (high tensile + high MW)
                elif tensile >= 0.75 and max_mw >= 800.0:
                    sa_thresh = 5.0
                    sa_slope = 1.5
                # 4. Small Molecule / Aliphatic Sponges / Drug Targets
                else:
                    sa_thresh = 4.5
                    sa_slope = 2.0

            return {
                "target_elasticity": float(targets.get("target_elasticity", 0.25)),
                "target_tensile": tensile,
                "target_toughness": toughness,
                "target_lightweight": float(targets.get("target_lightweight", 0.25)),
                "max_solvation_kcal": solvation,
                "min_wall_pressure_bar": float(targets.get("min_wall_pressure_bar", 15.0)),
                "max_molecular_weight": max_mw,
                "min_valency": min_val,
                "sa_threshold": sa_thresh,
                "sa_penalty_slope": sa_slope,
                "target_shear_modulus_proxy": float(targets.get("target_shear_modulus_proxy", 0.0)),
                "target_precursor_cost_usd": float(targets.get("target_precursor_cost_usd", 50.0)),
                "target_safety_tier_penalty": float(targets.get("target_safety_tier_penalty", 1.0)),
                "target_hydrophobic_contact_angle": float(targets.get("target_hydrophobic_contact_angle", 120.0)),
            }

        max_mw = default_max_mw
        min_rings = float(limits.get("min_aromatic_rings", 0))
        min_rot = float(limits.get("min_rotatable_bonds", 0))
        min_f = float(limits.get("min_fluorine_count", 0))

        # Default balanced targets
        target_elasticity = 0.25
        target_tensile = 0.25
        target_toughness = 0.25
        target_lightweight = 0.25

        # Heuristic biasing based on YAML goals
        if min_rot > 2:
            target_elasticity = 0.45
            target_tensile = 0.20
        elif min_rings >= 3:
            target_tensile = 0.50
            target_elasticity = 0.15
        elif min_f > 0:
            target_toughness = 0.40
            target_lightweight = 0.30

        # Normalize sum of weights
        w_sum = target_elasticity + target_tensile + target_toughness + target_lightweight
        target_elasticity /= w_sum
        target_tensile /= w_sum
        target_toughness /= w_sum
        target_lightweight /= w_sum

        return {
            "target_elasticity": float(target_elasticity),
            "target_tensile": float(target_tensile),
            "target_toughness": float(target_toughness),
            "target_lightweight": float(target_lightweight),
            "max_solvation_kcal": -3.0,
            "min_wall_pressure_bar": 15.0,
            "max_molecular_weight": max_mw,
            "min_valency": 2,
            "sa_threshold": 4.5,
            "sa_penalty_slope": 2.0,
            "target_shear_modulus_proxy": float(spec_data.get("target_shear_modulus_proxy", 0.0)),
            "target_precursor_cost_usd": float(spec_data.get("target_precursor_cost_usd", 50.0)),
            "target_safety_tier_penalty": float(spec_data.get("target_safety_tier_penalty", 1.0)),
            "target_hydrophobic_contact_angle": float(spec_data.get("target_hydrophobic_contact_angle", 120.0)),
        }

    PRECLOSED_TEMPLATES: ClassVar[Dict[str, Dict[str, Any]]] = {
        "PI_ISO": {
            "name": "PMDA_Diimide_Core",
            "smarts": "O=C1N([*:1])C(=O)c2cc3c(=O)n([*:2])c(=O)c3cc12",
            "description": "Pre-closed pyromellitic diimide core with exocyclic ports",
            "port_type": PORT_ANHYDRIDE,
            "is_scaffold": True,
        },
        "PIR": {
            "name": "PIR_Isocyanurate_Core",
            "smarts": "O=c1n([*:1])c(=O)n([*:2])c(=O)n1[*:3]",
            "description": "Pre-closed hexahydro-1,3,5-triazine-2,4,6-trione isocyanurate trimer core",
            "port_type": PORT_ISOCYANATE,
            "is_scaffold": True,
        },
        "Q4": {
            "name": "Q4_Silicate_Core",
            "smarts": "[Si](O[*:1])(O[*:2])(O[*:3])O[*:4]",
            "description": "Pre-closed tetrahedral orthosilicate core with 4 exocyclic silanol ports",
            "port_type": PORT_SILANOL,
            "is_scaffold": True,
        },
    }

    @classmethod
    def get_preclosed_template(cls, key: str, seed: int = 42) -> Optional[Dict[str, Any]]:
        """Returns 3D canonical fragment for a pre-closed ring template (PI_ISO, PIR, Q4)."""
        key_upper = key.upper().replace("-", "_")
        for k, tmpl in cls.PRECLOSED_TEMPLATES.items():
            if k == key_upper or key_upper in k:
                frag = cls.generate_canonical_3d_fragment(
                    tmpl["smarts"], name=tmpl["name"], seed=seed, port_type=tmpl.get("port_type")
                )
                if frag:
                    frag["is_scaffold"] = tmpl.get("is_scaffold", True)
                    frag["description"] = tmpl.get("description", "")
                return frag
        return None

    @classmethod
    def generate_canonical_3d_fragment(
        cls, smiles_or_smarts: str, name: str = "fragment", seed: int = 42, port_type: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Generates canonical local 3D coordinates and outward attachment normals for a building block.
        Strips RDKit [*:n] dummy atoms into 3D attachment port vectors.
        """
        key_upper = smiles_or_smarts.upper().replace("-", "_")
        if key_upper in cls.PRECLOSED_TEMPLATES:
            tmpl = cls.PRECLOSED_TEMPLATES[key_upper]
            smiles_or_smarts = tmpl["smarts"]
            if name == "fragment":
                name = tmpl["name"]
            if port_type is None:
                port_type = tmpl.get("port_type")

        mol = Chem.MolFromSmiles(smiles_or_smarts)
        if mol is None:
            mol = Chem.MolFromSmarts(smiles_or_smarts)
        if mol is None:
            return None

        # Track dummy attachment atoms (Z == 0)
        dummy_indices = set(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0)

        # Replace dummy atoms with H in a working copy for 3D embedding
        rw = Chem.RWMol(mol)
        dummy_port_info = []
        for d_idx in sorted(dummy_indices):
            d_atom = mol.GetAtomWithIdx(d_idx)
            nbrs = [n for n in d_atom.GetNeighbors() if n.GetIdx() not in dummy_indices]
            nbr_idx = nbrs[0].GetIdx() if nbrs else 0
            dummy_port_info.append((d_idx, nbr_idx))
            rw.GetAtomWithIdx(d_idx).SetAtomicNum(1)

        embed_mol = rw.GetMol()
        try:
            Chem.SanitizeMol(embed_mol)
        except (ValueError, RuntimeError):
            pass

        embed_h = Chem.AddHs(embed_mol)
        cids = list(AllChem.EmbedMultipleConfs(embed_h, numConfs=1, randomSeed=seed))
        if not cids:
            cids = list(AllChem.EmbedMultipleConfs(embed_h, numConfs=1, useRandomCoords=True, randomSeed=seed))
        if not cids:
            return None

        conf = embed_h.GetConformer(0)

        # Lennard-Jones Force Field parameter mapping
        lj_params = {
            1: (2.47, 15.0),
            5: (3.58, 47.8),
            6: (3.40, 43.3),
            7: (3.25, 85.5),
            8: (3.06, 105.8),
            9: (3.12, 30.7),
            14: (3.82, 156.0),
            15: (3.74, 100.0),
            16: (3.56, 125.0),
            17: (3.47, 127.9),
            35: (3.60, 160.0),
            53: (3.98, 200.0),
        }

        try:
            AllChem.ComputeGasteigerCharges(embed_h)
        except (ValueError, KeyError, RuntimeError):
            pass

        kek_mol = Chem.Mol(embed_h)
        try:
            Chem.Kekulize(kek_mol, clearAromaticFlags=True)
        except (ValueError, RuntimeError) as exc:
            logger.debug("Kekulization skipped for fragment %s: %s", name, exc)
            kek_mol = None

        ring_info = embed_h.GetRingInfo()
        atom_rings = ring_info.AtomRings()

        retained_atoms = []
        remap = {}
        new_idx = 0
        for i in range(embed_h.GetNumAtoms()):
            if i in dummy_indices:
                continue
            atom = embed_h.GetAtomWithIdx(i)
            z = atom.GetAtomicNum()
            pos = conf.GetAtomPosition(i)
            sigma, eps_k = lj_params.get(z, (3.40, 100.0))
            try:
                chg = float(atom.GetProp("_GasteigerCharge"))
                if np.isnan(chg) or np.isinf(chg):
                    chg = 0.0
            except (KeyError, ValueError):
                chg = 0.0

            ring_id = 0
            for r_idx, r_atoms in enumerate(atom_rings):
                if i in r_atoms:
                    ring_id = r_idx + 1
                    break

            remap[i] = new_idx
            retained_atoms.append(
                {
                    "index": new_idx,
                    "atomic_number": z,
                    "pos": (float(pos.x), float(pos.y), float(pos.z)),
                    "is_aromatic": atom.GetIsAromatic(),
                    "mass": float(atom.GetMass()),
                    "charge": chg,
                    "sigma": sigma,
                    "epsilon_k": eps_k,
                    "ring_id": ring_id,
                }
            )
            new_idx += 1

        bonds = []
        for b in embed_h.GetBonds():
            u = b.GetBeginAtomIdx()
            v = b.GetEndAtomIdx()
            if u in remap and v in remap:
                order_enum = b.GetBondType()
                if order_enum == Chem.BondType.SINGLE:
                    order = 1
                elif order_enum == Chem.BondType.DOUBLE:
                    order = 2
                elif order_enum == Chem.BondType.TRIPLE:
                    order = 3
                elif order_enum == Chem.BondType.AROMATIC:
                    order = 4
                    if kek_mol is not None:
                        u_z = embed_h.GetAtomWithIdx(u).GetAtomicNum()
                        v_z = embed_h.GetAtomWithIdx(v).GetAtomicNum()
                        if u_z != 6 or v_z != 6:
                            kb = kek_mol.GetBondBetweenAtoms(u, v)
                            if kb is not None and kb.GetBondType() == Chem.BondType.SINGLE:
                                order = 1
                else:
                    order = 1
                is_rot = (
                    order == 1
                    and not b.IsInRing()
                    and b.GetBeginAtom().GetDegree() > 1
                    and b.GetEndAtom().GetDegree() > 1
                )
                bonds.append(
                    {
                        "atom_u": remap[u],
                        "atom_v": remap[v],
                        "bond_order": order,
                        "is_rotatable": is_rot,
                    }
                )

        ports = []
        for d_idx, nbr_idx in dummy_port_info:
            p_d = np.array(conf.GetAtomPosition(d_idx))
            p_nbr = np.array(conf.GetAtomPosition(nbr_idx))
            vec = p_d - p_nbr
            norm = np.linalg.norm(vec)
            normal = (vec / max(1e-6, norm)).tolist()
            mapped_nbr = remap.get(nbr_idx, 0)
            inferred_port = port_type if port_type is not None else infer_port_type(mol, d_idx, name=name)
            ports.append(
                {
                    "origin_atom": mapped_nbr,
                    "pos": retained_atoms[mapped_nbr]["pos"],
                    "normal": normal,
                    "port_type": inferred_port,
                }
            )

        mw = sum(a["mass"] for a in retained_atoms)
        return {
            "name": name,
            "smiles": smiles_or_smarts,
            "num_atoms": len(retained_atoms),
            "atoms": retained_atoms,
            "num_bonds": len(bonds),
            "bonds": bonds,
            "num_ports": len(ports),
            "ports": ports,
            "molecular_weight": float(mw),
        }

    @classmethod
    def extract_fragments_from_spec(cls, spec_data: Dict[str, Any], seed: int = 42) -> List[Dict[str, Any]]:
        """
        Extracts scaffolds and building blocks from a material specification dictionary,
        deriving canonical 3D coordinates, reactive port types, and querying precursor cost $/kg
        and safety tier from MaterialRegistry.
        """
        fragments: List[Dict[str, Any]] = []

        # 1. Scaffolds
        scaffolds = spec_data.get("scaffolds", [])
        if isinstance(scaffolds, list):
            for s in scaffolds:
                sm = s.get("smarts") or s.get("smiles")
                if not sm:
                    continue
                s_id = s.get("id", "scaffold")
                s_name = s.get("name", s_id)
                cost, safety = query_material_cost_and_safety(s_id)
                frag = cls.generate_canonical_3d_fragment(sm, name=s_name, seed=seed)
                if frag is not None:
                    frag["id"] = s_id
                    frag["is_scaffold"] = True
                    frag["is_cap"] = False
                    frag["is_linker"] = False
                    frag["cost_usd_per_kg"] = float(s.get("cost_usd_per_kg", cost))
                    frag["safety_tier"] = int(s.get("safety_tier", safety))
                    fragments.append(frag)

        # 2. Building blocks
        building_blocks = spec_data.get("building_blocks", {})
        block_groups = (
            building_blocks.values()
            if isinstance(building_blocks, dict)
            else (building_blocks if isinstance(building_blocks, list) else [])
        )
        for group in block_groups:
            if not isinstance(group, list):
                continue
            for b in group:
                if not isinstance(b, dict):
                    continue
                sm = b.get("smiles") or b.get("smarts")
                if not sm:
                    continue
                b_id = b.get("id", "building_block")
                b_name = b.get("name", b_id)
                cost, safety = query_material_cost_and_safety(b_id)
                frag = cls.generate_canonical_3d_fragment(sm, name=b_name, seed=seed)
                if frag is not None:
                    frag["id"] = b_id
                    frag["is_scaffold"] = False
                    frag["is_cap"] = "cap" in b_id.lower()
                    frag["is_linker"] = "linker" in b_id.lower() or "linear" in b_id.lower() or "bridge" in b_id.lower()
                    frag["cost_usd_per_kg"] = float(b.get("cost_usd_per_kg", cost))
                    frag["safety_tier"] = int(b.get("safety_tier", safety))
                    fragments.append(frag)

        return fragments

    @staticmethod
    def prepare_attachable_fragment(frag_dict: Dict[str, Any], port_index: int = 0) -> Tuple[Dict[str, Any], int]:
        """
        Prepares a fragment for incoming C-FFI attachment by placing the selected port's
        origin_atom at atom index 0 (matching C ft->root_atom_idx == 0) and consuming that
        incoming port from outgoing ports so only remaining reactive sites stay open.
        """
        ports = list(frag_dict.get("ports", []))
        if not ports:
            return dict(frag_dict), PORT_GENERIC

        p_idx = port_index % len(ports)
        chosen_port = ports[p_idx]
        root_idx = int(chosen_port["origin_atom"])
        root_port_type = int(chosen_port.get("port_type", PORT_GENERIC))

        atoms = [dict(a) for a in frag_dict.get("atoms", [])]
        bonds = [dict(b) for b in frag_dict.get("bonds", [])]
        rem_ports = [dict(p) for idx, p in enumerate(ports) if idx != p_idx]

        if root_idx != 0 and 0 < root_idx < len(atoms):
            atoms[0], atoms[root_idx] = atoms[root_idx], atoms[0]
            atoms[0]["index"] = 0
            atoms[root_idx]["index"] = root_idx
            swap = {0: root_idx, root_idx: 0}
            for b in bonds:
                b["atom_u"] = swap.get(int(b["atom_u"]), int(b["atom_u"]))
                b["atom_v"] = swap.get(int(b["atom_v"]), int(b["atom_v"]))
            for p in rem_ports:
                p["origin_atom"] = swap.get(int(p["origin_atom"]), int(p["origin_atom"]))

        out = dict(frag_dict)
        out["atoms"] = atoms
        out["bonds"] = bonds
        out["ports"] = rem_ports
        out["num_ports"] = len(rem_ports)
        return out, root_port_type

    @staticmethod
    def _attach_dummy_port(rw: Chem.RWMol, atom_idx: int, map_num: int) -> None:
        """Attaches an indexed dummy port atom [*:map_num] to atom_idx via a single bond."""
        dummy = Chem.Atom(0)
        dummy.SetAtomMapNum(map_num)
        d_idx = rw.AddAtom(dummy)
        rw.AddBond(atom_idx, d_idx, Chem.BondType.SINGLE)

    @staticmethod
    def _finalize_activated_mol(rw: Chem.RWMol, port_type: int) -> Tuple[str, int]:
        """Sanitizes an RWMol and returns (canonical_smiles, port_type)."""
        out_mol = rw.GetMol()
        Chem.SanitizeMol(out_mol)
        return Chem.MolToSmiles(out_mol), port_type

    @classmethod
    def _build_activated_smiles(
        cls,
        smiles: str,
        *,
        partner_port_types: Optional[set[int]] = None,
        silane_root_on_si: bool = False,
    ) -> Tuple[Optional[str], int]:
        """
        Converts a raw monomer SMILES (without [*:n] dummy atoms) into a port-annotated
        reactive SMILES and returns (annotated_smiles, inferred_port_type).
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, PORT_GENERIC

        partner_types = partner_port_types or set()

        # 1. Cyclic Anhydride -> Pre-closed Cyclic Imide with [*:n] on N
        anh_pat = Chem.MolFromSmarts("[#6;R](=[#8X1])[#8;R][#6;R](=[#8X1])")
        anh_matches = mol.GetSubstructMatches(anh_pat)
        if anh_matches:
            rw = Chem.RWMol(mol)
            for k, m in enumerate(anh_matches, start=1):
                o_idx = m[2]
                rw.GetAtomWithIdx(o_idx).SetAtomicNum(7)
                cls._attach_dummy_port(rw, o_idx, k)
            return cls._finalize_activated_mol(rw, PORT_ANHYDRIDE)

        # 2. Alkoxysilane / Silanol -> Hydrolyzed [Si]-O-[*:n] (or [*:1][Si](O[*:k])... for linkers)
        si_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 14]
        if si_atoms:
            rw = Chem.RWMol(mol)
            to_remove: set[int] = set()
            port_attachments: list[tuple[int, int]] = []
            map_counter = 1

            for si_idx in si_atoms:
                for nbr in mol.GetAtomWithIdx(si_idx).GetNeighbors():
                    if nbr.GetAtomicNum() != 8:
                        continue
                    o_idx = nbr.GetIdx()
                    other_nbrs = [n for n in nbr.GetNeighbors() if n.GetIdx() != si_idx]
                    if any(n.GetAtomicNum() == 14 for n in other_nbrs):
                        continue
                    if other_nbrs:
                        stack = [n.GetIdx() for n in other_nbrs]
                        visited = {si_idx, o_idx}
                        while stack:
                            cur = stack.pop()
                            if cur in visited:
                                continue
                            visited.add(cur)
                            to_remove.add(cur)
                            for nn in mol.GetAtomWithIdx(cur).GetNeighbors():
                                if nn.GetIdx() not in visited:
                                    stack.append(nn.GetIdx())
                    if silane_root_on_si and map_counter == 1:
                        to_remove.add(o_idx)
                        port_attachments.append((si_idx, map_counter))
                    else:
                        port_attachments.append((o_idx, map_counter))
                    map_counter += 1

            if port_attachments:
                for host_idx, m_num in port_attachments:
                    cls._attach_dummy_port(rw, host_idx, m_num)
                for r_idx in sorted(to_remove, reverse=True):
                    rw.RemoveAtom(r_idx)
                return cls._finalize_activated_mol(rw, PORT_ALKOXYSILANE if silane_root_on_si else PORT_SILANOL)

        # 3. Isocyanate (-N=C=O)
        nco_matches = mol.GetSubstructMatches(Chem.MolFromSmarts("[NX2]=[CX2]=[OX1]"))
        if nco_matches:
            rw = Chem.RWMol(mol)
            if PORT_ANHYDRIDE in partner_types:
                to_remove_nco: set[int] = set()
                for k, (n_idx, c_idx, o_idx) in enumerate(nco_matches, start=1):
                    c_hosts = [a.GetIdx() for a in mol.GetAtomWithIdx(n_idx).GetNeighbors() if a.GetIdx() != c_idx]
                    if c_hosts:
                        cls._attach_dummy_port(rw, c_hosts[0], k)
                        to_remove_nco.update((n_idx, c_idx, o_idx))
                for r_idx in sorted(to_remove_nco, reverse=True):
                    rw.RemoveAtom(r_idx)
            else:
                for k, (n_idx, c_idx, _o_idx) in enumerate(nco_matches, start=1):
                    b = rw.GetBondBetweenAtoms(n_idx, c_idx)
                    if b is not None:
                        b.SetBondType(Chem.BondType.SINGLE)
                    cls._attach_dummy_port(rw, c_idx, k)
            return cls._finalize_activated_mol(rw, PORT_ISOCYANATE)

        # 4. Primary Amine (-NH2)
        amine_matches = mol.GetSubstructMatches(Chem.MolFromSmarts("[NX3;H2;!$(NC=O)]"))
        if amine_matches:
            rw = Chem.RWMol(mol)
            if PORT_ANHYDRIDE in partner_types:
                to_remove_nh2: set[int] = set()
                for k, (n_idx,) in enumerate(amine_matches, start=1):
                    c_hosts = [a.GetIdx() for a in mol.GetAtomWithIdx(n_idx).GetNeighbors()]
                    if c_hosts:
                        cls._attach_dummy_port(rw, c_hosts[0], k)
                        to_remove_nh2.add(n_idx)
                for r_idx in sorted(to_remove_nh2, reverse=True):
                    rw.RemoveAtom(r_idx)
            else:
                for k, (n_idx,) in enumerate(amine_matches, start=1):
                    cls._attach_dummy_port(rw, n_idx, k)
            return cls._finalize_activated_mol(rw, PORT_AMINE)

        # 5. Carboxylic Acid (-C(=O)OH)
        cooh_matches = mol.GetSubstructMatches(Chem.MolFromSmarts("[CX3](=[OX1])[OX2H]"))
        if cooh_matches:
            rw = Chem.RWMol(mol)
            to_remove_oh: set[int] = set()
            for k, (c_idx, _o_dbl, oh_idx) in enumerate(cooh_matches, start=1):
                cls._attach_dummy_port(rw, c_idx, k)
                to_remove_oh.add(oh_idx)
            for r_idx in sorted(to_remove_oh, reverse=True):
                rw.RemoveAtom(r_idx)
            return cls._finalize_activated_mol(rw, PORT_CARBOXYL)

        # 6. Epoxide (3-membered oxirane ring)
        epox_matches = mol.GetSubstructMatches(Chem.MolFromSmarts("[C;R1]1[O;R1][C;R1]1"))
        if epox_matches:
            rw = Chem.RWMol(mol)
            for k, (c1_idx, o_idx, _c2_idx) in enumerate(epox_matches, start=1):
                rw.RemoveBond(c1_idx, o_idx)
                cls._attach_dummy_port(rw, c1_idx, k)
            return cls._finalize_activated_mol(rw, PORT_EPOXIDE)

        # 7. Vinyl (-CH=CH2)
        vinyl_matches = mol.GetSubstructMatches(Chem.MolFromSmarts("[CX3;H2]=[CX3]"))
        if vinyl_matches:
            rw = Chem.RWMol(mol)
            for k, (c1_idx, c2_idx) in enumerate(vinyl_matches, start=1):
                b = rw.GetBondBetweenAtoms(c1_idx, c2_idx)
                if b is not None:
                    b.SetBondType(Chem.BondType.SINGLE)
                cls._attach_dummy_port(rw, c1_idx, k)
            return cls._finalize_activated_mol(rw, PORT_VINYL)

        # 8. Simple X-H attachment groups (Hydroxyl / Thiol)
        for smarts, pt in (("[OX2H;!$(OC=O)]", PORT_HYDROXYL), ("[SX2H]", PORT_THIOL)):
            matches = mol.GetSubstructMatches(Chem.MolFromSmarts(smarts))
            if matches:
                rw = Chem.RWMol(mol)
                for k, (atom_idx,) in enumerate(matches, start=1):
                    cls._attach_dummy_port(rw, atom_idx, k)
                return cls._finalize_activated_mol(rw, pt)

        return None, PORT_GENERIC

    @classmethod
    def activate_monomer_smiles(
        cls,
        smiles_or_smarts: str,
        *,
        name: str = "monomer",
        partner_port_types: Optional[set[int]] = None,
        role: str = "auto",
        seed: int = 42,
        cost_usd_per_kg: Optional[float] = None,
        safety_tier: Optional[int] = None,
        port_type: Optional[int] = None,
    ) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """
        Converts a monomer SMILES or port-annotated SMARTS into reactive 3D fragment(s)
        ready for CDFTSwarmEnv.register_fragment().
        """
        if not smiles_or_smarts or not smiles_or_smarts.strip():
            return []

        if cost_usd_per_kg is None or safety_tier is None:
            q_cost, q_safety = query_material_cost_and_safety(name)
            cost_val = float(q_cost if cost_usd_per_kg is None else cost_usd_per_kg)
            safety_val = int(q_safety if safety_tier is None else safety_tier)
        else:
            cost_val = float(cost_usd_per_kg)
            safety_val = int(safety_tier)

        mol_check = Chem.MolFromSmiles(smiles_or_smarts) or Chem.MolFromSmarts(smiles_or_smarts)
        if mol_check is None:
            return []

        has_dummy = any(a.GetAtomicNum() == 0 for a in mol_check.GetAtoms())
        results: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

        if has_dummy:
            frag = cls.generate_canonical_3d_fragment(smiles_or_smarts, name=name, seed=seed, port_type=port_type)
            if frag is None or not frag.get("ports"):
                return []
            inferred_pt = port_type if port_type is not None else int(frag["ports"][0].get("port_type", PORT_GENERIC))
            if role in ("scaffold", "both", "auto"):
                results.append(
                    (
                        frag,
                        {
                            "is_scaffold": True,
                            "port_type": inferred_pt,
                            "cost_usd_per_kg": cost_val,
                            "safety_tier": safety_val,
                        },
                    )
                )
            if role in ("linker", "cap", "both") or (role == "auto" and len(frag["ports"]) >= 2):
                att_frag, root_pt = cls.prepare_attachable_fragment(frag, port_index=0)
                results.append(
                    (
                        att_frag,
                        {
                            "is_linker": role != "cap",
                            "is_cap": role == "cap",
                            "port_type": port_type if port_type is not None else root_pt,
                            "cost_usd_per_kg": cost_val,
                            "safety_tier": safety_val,
                        },
                    )
                )
            return results

        # Raw monomer SMILES: activate functional groups
        is_silane = any(a.GetAtomicNum() == 14 for a in mol_check.GetAtoms())

        if role in ("scaffold", "both", "auto"):
            scaff_sm, scaff_pt = cls._build_activated_smiles(
                smiles_or_smarts, partner_port_types=partner_port_types, silane_root_on_si=False
            )
            if scaff_sm:
                pt_use = port_type if port_type is not None else scaff_pt
                scaff_frag = cls.generate_canonical_3d_fragment(scaff_sm, name=name, seed=seed, port_type=pt_use)
                if scaff_frag and scaff_frag.get("ports"):
                    results.append(
                        (
                            scaff_frag,
                            {
                                "is_scaffold": True,
                                "port_type": pt_use,
                                "cost_usd_per_kg": cost_val,
                                "safety_tier": safety_val,
                            },
                        )
                    )

        if role in ("linker", "cap", "both") or (role == "auto" and not results):
            link_sm, link_pt = cls._build_activated_smiles(
                smiles_or_smarts,
                partner_port_types=partner_port_types,
                silane_root_on_si=is_silane,
            )
            if link_sm:
                pt_use = port_type if port_type is not None else link_pt
                link_frag = cls.generate_canonical_3d_fragment(
                    link_sm, name=name, seed=seed, port_type=None if is_silane else pt_use
                )
                if link_frag and link_frag.get("ports"):
                    p_idx = 0
                    if is_silane:
                        for i, p in enumerate(link_frag["ports"]):
                            oa = int(p["origin_atom"])
                            if link_frag["atoms"][oa]["atomic_number"] == 14:
                                p_idx = i
                                break
                    att_frag, root_pt = cls.prepare_attachable_fragment(link_frag, port_index=p_idx)
                    results.append(
                        (
                            att_frag,
                            {
                                "is_linker": role != "cap",
                                "is_cap": role == "cap",
                                "port_type": port_type if port_type is not None else root_pt,
                                "cost_usd_per_kg": cost_val,
                                "safety_tier": safety_val,
                            },
                        )
                    )

        return results

    @classmethod
    def probe_monomer_port_type(cls, smiles_or_smarts: str, *, name: str = "monomer") -> Optional[int]:
        """2D port-type probe matching activate_monomer_smiles(..., role='scaffold') without 3D embedding."""
        if not smiles_or_smarts or not smiles_or_smarts.strip():
            return None
        mol = Chem.MolFromSmiles(smiles_or_smarts) or Chem.MolFromSmarts(smiles_or_smarts)
        if mol is None:
            return None
        if dummy_idxs := [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]:
            return int(infer_port_type(mol, dummy_idxs[0], name=name))
        scaff_sm, scaff_pt = cls._build_activated_smiles(smiles_or_smarts, silane_root_on_si=False)
        return int(scaff_pt) if scaff_sm is not None else None


get_preclosed_template = SwarmSpecLoader.get_preclosed_template
generate_canonical_3d_fragment = SwarmSpecLoader.generate_canonical_3d_fragment
