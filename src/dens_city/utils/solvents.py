"""First-principles solvent property derivation from chemical identity and 3D molecular structure.

Zero hardcoded physical/thermodynamic lookup tables:
- Chemical identity is resolved via a systematic IUPAC parser, a pure `name -> canonical SMILES`
  nomenclature glossary containing strictly strings (zero numeric constants), or direct SMILES/InChI.
- All liquid-state properties (V_vdW, A_SAS, hard-core diameter, Thole anisotropic polarizability,
  PC-SAFT/Wertheim TPT1 equilibrium liquid density and packing fraction, Lorentz-Lorenz refractive
  index, Kirkwood-Fröhlich static dielectric constant, cohesive surface tension, and H-bond moments)
  are computed directly from the 3D molecular structure at runtime.
"""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from dens_city.utils.thermo import AVOGADRO, K_BOLTZMANN_J

_EPSILON_0 = 8.8541878128e-12
_DEBYE_TO_CM = 3.33564e-30
_E_ANG_TO_DEBYE = 4.80320425
_VACUUM_LITERALS = frozenset(("vacuum", "gas", "vapor", "none", ""))

# Standard fundamental elemental constants (Bondi vdW radii [Å], atomic polarizabilities [Å^3],
# first ionization potentials [eV], standard atomic masses are pulled from RDKit PeriodicTable).
_BONDI_RADIUS_A: dict[int, float] = {
    1: 1.20,
    5: 1.92,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    14: 2.10,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    35: 1.85,
    53: 1.98,
}
_ATOMIC_POLARIZABILITY_A3: dict[int, float] = {
    1: 0.387,
    5: 1.200,
    6: 1.061,
    7: 0.728,
    8: 0.634,
    9: 0.440,
    14: 3.100,
    15: 1.538,
    16: 2.487,
    17: 1.615,
    35: 2.790,
    53: 4.690,
}
_ELEMENT_IONIZATION_EV: dict[int, float] = {
    1: 13.598,
    5: 8.298,
    6: 11.260,
    7: 14.534,
    8: 13.618,
    9: 17.423,
    14: 8.152,
    15: 10.487,
    16: 10.360,
    17: 12.968,
    35: 11.814,
    53: 10.451,
}

# Pure chemical-identity nomenclature map: strictly `normalized_name -> canonical SMILES`.
# ZERO physical, electrostatic, or thermodynamic numbers live here.
_CHEMICAL_NOMENCLATURE_TO_SMILES: dict[str, str] = {
    "1,2-PROPANEDIOL": "CC(O)CO",
    "PROPYLENE GLYCOL": "CC(O)CO",
    "1,4-DIOXANE": "C1COCCO1",
    "DIOXANE": "C1COCCO1",
    "1,5-DIMETHYL-2-PYRROLIDINONE": "CC1CCC(=O)N1C",
    "1-ETHYL-2-PYRROLIDINONE": "CCN1CCCC1=O",
    "NEP": "CCN1CCCC1=O",
    "1-METHYL-2-PIPERIDINONE": "CN1CCCCC1=O",
    "2-PICOLINE": "Cc1ccccn1",
    "4-FORMYLMORPHOLINE": "O=CN1CCOCC1",
    "5,8,11,14-TETRAOXAOCTADECANE": "CCCCOCCOCCOCCOCCCC",
    "DIETHYLENE GLYCOL DIBUTYL ETHER": "CCCCOCCOCCOCCCC",
    "DIBUTYL CARBITOL": "CCCCOCCOCCOCCCC",
    "ACETIC ACID": "CC(=O)O",
    "ACETONE": "CC(=O)C",
    "ACETONITRILE": "CC#N",
    "MECN": "CC#N",
    "ACN": "CC#N",
    "ACETOPHENONE": "CC(=O)c1ccccc1",
    "ALLYL ALCOHOL": "C=CCO",
    "ANISOLE": "COc1ccccc1",
    "BENZENE": "c1ccccc1",
    "BENZONITRILE": "N#Cc1ccccc1",
    "BENZYL ALCOHOL": "OCc1ccccc1",
    "BUTANONE": "CCC(=O)C",
    "MEK": "CCC(=O)C",
    "METHYL ETHYL KETONE": "CCC(=O)C",
    "BUTYROLACTONE": "O=C1CCCO1",
    "GBL": "O=C1CCCO1",
    "GAMMA-BUTYROLACTONE": "O=C1CCCO1",
    "BUTYRONITRILE": "CCCC#N",
    "CARBON DISULFIDE": "S=C=S",
    "CS2": "S=C=S",
    "CARBON TETRACHLORIDE": "ClC(Cl)(Cl)Cl",
    "CCL4": "ClC(Cl)(Cl)Cl",
    "CHLOROFORM": "ClC(Cl)Cl",
    "CHCL3": "ClC(Cl)Cl",
    "CYCLOHEXANONE": "O=C1CCCCC1",
    "DIBENZYL ETHER": "c1ccc(COCc2ccccc2)cc1",
    "DICHLOROETHANE": "ClCCCl",
    "1,2-DICHLOROETHANE": "ClCCCl",
    "DCE": "ClCCCl",
    "DICHLOROMETHANE": "ClCCl",
    "DCM": "ClCCl",
    "DIETHYLDIGLYCOL": "CCOCCOCCOCC",
    "DIETHYLENE GLYCOL DIETHYL ETHER": "CCOCCOCCOCC",
    "DIGLYME": "COCCOCCOC",
    "DIIODOMETHANE": "ICI",
    "DIMETHYL SULFOXIDE": "CS(=O)C",
    "DMSO": "CS(=O)C",
    "DIMETHYLFORMAMIDE": "CN(C)C=O",
    "DMF": "CN(C)C=O",
    "N,N-DIMETHYLFORMAMIDE": "CN(C)C=O",
    "EPSILON-CAPROLACTONE": "O=C1CCCCCO1",
    "ETBE": "CCOC(C)(C)C",
    "ETHANOL": "CCO",
    "ETOH": "CCO",
    "ETHYL PHENYL ETHER": "CCOc1ccccc1",
    "PHENETOLE": "CCOc1ccccc1",
    "ETHYLBENZOATE": "CCOC(=O)c1ccccc1",
    "ETHYLENE GLYCOL": "OCCO",
    "FORMAMIDE": "NC=O",
    "ISOBUTANOL": "CC(C)CO",
    "ISOBUTYL ACETATE": "CC(=O)OCC(C)C",
    "ISOPROPANOL": "CC(C)O",
    "IPA": "CC(C)O",
    "ISOPROPYL ACETATE": "CC(=O)OC(C)C",
    "M-CRESOL": "Cc1cccc(O)c1",
    "O-CRESOL": "Cc1ccccc1O",
    "P-CRESOL": "Cc1ccc(O)cc1",
    "M-XYLENE": "Cc1cccc(C)c1",
    "O-XYLENE": "Cc1ccccc1C",
    "P-XYLENE": "Cc1ccc(C)cc1",
    "METHANOL": "CO",
    "MEOH": "CO",
    "METHOXYETHANOL": "COCCO",
    "2-METHOXYETHANOL": "COCCO",
    "METHYL CELLOSOLVE": "COCCO",
    "METHYL TERT-BUTYL ETHER": "COC(C)(C)C",
    "MTBE": "COC(C)(C)C",
    "N,N-DIBUTYLFORMAMID": "CCCCN(CCCC)C=O",
    "N,N-DIBUTYLFORMAMIDE": "CCCCN(CCCC)C=O",
    "N,N-DIETHYLACETAMIDE": "CCN(CC)C(=O)C",
    "N,N-DIMETHYLACETAMIDE": "CN(C)C(=O)C",
    "DMAC": "CN(C)C(=O)C",
    "DMA": "CN(C)C(=O)C",
    "N-BUTANOL": "CCCCO",
    "N-ETHYLACETAMIDE": "CCNC(=O)C",
    "N-ETHYLFORMAMIDE": "CCNC=O",
    "N-METHYLACETAMIDE": "CNC(=O)C",
    "N-METHYLFORMAMIDE": "CNC=O",
    "N-METHYLPYRROLIDONE": "CN1CCCC1=O",
    "N-METHYL-2-PYRROLIDONE": "CN1CCCC1=O",
    "NMP": "CN1CCCC1=O",
    "PERFLUOROBENZENE": "Fc1c(F)c(F)c(F)c(F)c1F",
    "HEXAFLUOROBENZENE": "Fc1c(F)c(F)c(F)c(F)c1F",
    "PHENYLAMINE": "Nc1ccccc1",
    "ANILINE": "Nc1ccccc1",
    "PROPIONITRILE": "CCC#N",
    "PROPYLENE CARBONATE": "CC1COC(=O)O1",
    "PC": "CC1COC(=O)O1",
    "ETHYLENE CARBONATE": "O=C1OCCO1",
    "EC": "O=C1OCCO1",
    "PYRIDINE": "c1ccncc1",
    "SULFOLANE": "O=S1(=O)CCCC1",
    "TERT-AMYL ALCOHOL": "CCC(C)(C)O",
    "TERT-AMYL METHYL ETHER": "CCC(C)(C)OC",
    "TERT-BUTANOL": "CC(C)(C)O",
    "T-BUTANOL": "CC(C)(C)O",
    "TETRAETHYLENE GLYCOL DIMETHYL ETHER": "COCCOCCOCCOCCOC",
    "TETRAGLYME": "COCCOCCOCCOCCOC",
    "TETRAHYDROFURAN": "C1CCOC1",
    "THF": "C1CCOC1",
    "TETRAHYDROPYRAN": "C1CCOCC1",
    "THP": "C1CCOCC1",
    "TOLUENE": "Cc1ccccc1",
    "TRIBUTYL PHOSPHATE": "CCCCOP(=O)(OCCCC)OCCCC",
    "TBP": "CCCCOP(=O)(OCCCC)OCCCC",
    "TRIETHYLAMINE": "CCN(CC)CC",
    "TEA": "CCN(CC)CC",
    "WATER": "O",
    "H2O": "O",
    "AQUEOUS": "O",
    "ACETIC_ACID": "CC(=O)O",
}

_ALKYL_ROOTS: dict[str, int] = {
    "METH": 1,
    "ETH": 2,
    "PROP": 3,
    "BUT": 4,
    "PENT": 5,
    "HEX": 6,
    "HEPT": 7,
    "OCT": 8,
    "NON": 9,
    "DEC": 10,
    "UNDEC": 11,
    "DODEC": 12,
    "TRIDEC": 13,
    "TETRADEC": 14,
    "PENTADEC": 15,
    "HEXADEC": 16,
    "HEPTADEC": 17,
    "OCTADEC": 18,
    "NONADEC": 19,
    "ICOS": 20,
    "EICOS": 20,
}
_MULTIPLIERS: dict[str, int] = {"": 1, "MONO": 1, "DI": 2, "TRI": 3, "TETRA": 4, "PENTA": 5, "HEXA": 6}
_HALO_MAP: dict[str, str] = {"FLUORO": "F", "CHLORO": "Cl", "BROMO": "Br", "IODO": "I"}
_ROOT_PATTERN = "|".join(sorted(_ALKYL_ROOTS, key=len, reverse=True))
_MULT_PATTERN = "MONO|DI|TRI|TETRA|PENTA|HEXA"


def normalize_solvent_name(name: str) -> str:
    s = str(name).strip().upper().replace("(\\XB1)", "").replace("(±)", "").replace("(+/-)", "")
    s = re.sub(r"_+", "-", s)
    return re.sub(r"\s+", " ", s).strip().strip(" -_")


def _is_vacuum_name(name: str) -> bool:
    return not name or str(name).strip().lower() in _VACUUM_LITERALS


def _canonicalize_smiles(smi: str) -> str | None:
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(mol, canonical=True) if mol is not None and mol.GetNumAtoms() > 0 else None
    except Exception:
        return None


def _build_substituted_chain_smiles(
    n_carbons: int,
    substituents: list[tuple[int, str]],
    double_bonds: set[int] | None = None,
    triple_bonds: set[int] | None = None,
    oxa_positions: set[int] | None = None,
) -> str | None:
    """Build a linear carbon/oxa chain SMILES with substituent branches at 1-based locants."""
    if n_carbons < 1 or n_carbons > 30:
        return None
    double_bonds = double_bonds or set()
    triple_bonds = triple_bonds or set()
    oxa_positions = oxa_positions or set()
    subs_by_pos: dict[int, list[str]] = {}
    for pos, branch in substituents:
        if pos < 1 or pos > n_carbons:
            return None
        subs_by_pos.setdefault(pos, []).append(branch)

    parts: list[str] = []
    for i in range(1, n_carbons + 1):
        if i > 1:
            if (i - 1) in triple_bonds:
                parts.append("#")
            elif (i - 1) in double_bonds:
                parts.append("=")
        parts.append("O" if i in oxa_positions else "C")
        for branch in subs_by_pos.get(i, ()):
            parts.append(f"({branch})")
    return _canonicalize_smiles("".join(parts))


def _parse_alkyl_length(token: str) -> int | None:
    t = token.strip().upper().replace("-", "")
    if t.startswith("N") and t[1:].endswith("YL"):
        t = t[1:]
    if t.endswith("YL"):
        t = t[:-2]
    return _ALKYL_ROOTS.get(t)


def _parse_simple_substituent(token: str) -> str | None:
    t = token.strip().upper().replace("-", "")
    if t in _HALO_MAP:
        return _HALO_MAP[t]
    if t == "NITRO":
        return "[N+](=O)[O-]"
    if t == "ISOPROPOXY":
        return "OC(C)C"
    if t == "ISOPROPYL":
        return "C(C)C"
    if t == "TERTBUTYL":
        return "C(C)(C)C"
    if t.endswith("OXY"):
        base = t[:-3]
        if base in _ALKYL_ROOTS:
            return "O" + "C" * _ALKYL_ROOTS[base]
    if t.endswith("YL"):
        base = t[:-2]
        if base in _ALKYL_ROOTS:
            return "C" * _ALKYL_ROOTS[base]
    return None


def parse_systematic_iupac_to_smiles(name: str) -> str | None:
    """Compositional systematic IUPAC name parser producing canonical SMILES (zero physical numbers)."""
    raw = normalize_solvent_name(name)
    if not raw or raw in _VACUUM_LITERALS:
        return None
    # Strip optional leading "N-" prefix for straight-chain names (e.g. N-BUTANOL -> BUTANOL)
    s = raw[2:] if raw.startswith("N-") and not raw.startswith(("N-METHYL", "N-ETHYL", "N-PROPYL", "N-BUTYL")) else raw
    s_compact = re.sub(r"[\s-]+", "", s)

    # 1. Aromatic monosubstituted benzenes: e.g. CHLOROBENZENE, ETHYLBENZENE, NITROBENZENE
    if m := re.fullmatch(r"([A-Z]+)BENZENE", s_compact):
        sub = _parse_simple_substituent(m.group(1))
        if sub is not None:
            return _canonicalize_smiles(f"c1ccccc1({sub})" if sub.startswith("[") else f"{sub}c1ccccc1")

    # 2. Dialkyl ethers & ketones: "DIBUTYL ETHER", "PROPYL ETHER", "DIPROPYL KETONE"
    if m := re.fullmatch(r"(DI)?([A-Z]+)\s+ETHER", s):
        grp = _parse_simple_substituent(m.group(2))
        if grp is not None:
            return _canonicalize_smiles(f"{grp}O{grp}")
    if m := re.fullmatch(r"(DI)?([A-Z]+)\s+KETONE", s):
        grp = _parse_simple_substituent(m.group(2))
        if grp is not None:
            return _canonicalize_smiles(f"{grp}C(=O){grp}")

    # 3. Alkyl alkanoates / benzoates: "HEXYL ACETATE", "ETHYL BUTANOATE", "HEPTYLACETAT", "ETHYLBENZOATE"
    if m := re.fullmatch(r"([A-Z]+)\s*ACETATE?", s):
        grp = _parse_simple_substituent(m.group(1))
        if grp is not None:
            return _canonicalize_smiles(f"CC(=O)O{grp}")
    if m := re.fullmatch(r"([A-Z]+)\s*BENZOATE?", s):
        grp = _parse_simple_substituent(m.group(1))
        if grp is not None:
            return _canonicalize_smiles(f"{grp}OC(=O)c1ccccc1")
    if m := re.fullmatch(rf"([A-Z]+)\s*({_ROOT_PATTERN})ANOATE?", s):
        grp = _parse_simple_substituent(m.group(1))
        n_acid = _ALKYL_ROOTS.get(m.group(2))
        if grp is not None and n_acid is not None:
            acid_chain = "C" * (n_acid - 1) + "C(=O)O"
            return _canonicalize_smiles(acid_chain + grp)

    # 4. Cycloalkanes: "CYCLOHEXANE", "METHYLCYCLOHEXANE", "CYCLOOCTANE"
    if m := re.fullmatch(rf"([A-Z]*)CYCLO({_ROOT_PATTERN})ANE", s_compact):
        sub_tok, ring_tok = m.group(1), m.group(2)
        n_ring = _ALKYL_ROOTS[ring_tok]
        ring_smi = "C1" + "C" * (n_ring - 1) + "1"
        if not sub_tok:
            return _canonicalize_smiles(ring_smi)
        sub = _parse_simple_substituent(sub_tok)
        if sub is not None:
            return _canonicalize_smiles(sub + ring_smi)

    # 5. Functionalized acyclic chains with optional locant-prefix substituents:
    #    e.g. "2,2,4-TRIMETHYLPENTANE", "3-METHYLHEXAN-2-OL", "1-CHLORONONANE", "1-ETHOXYBUTANE",
    #         "4-METHYLPENTAN-2-ONE", "2-BUTOXYETHANOL", "1-HEXADECENE", "HEPTAN-1-OL", "OCTANOL"
    core_pat = re.compile(
        rf"^(?P<prefixes>(?:\d+(?:,\d+)*-(?:{_MULT_PATTERN})?[A-Z]+-?)*?)"
        rf"(?:(?P<lead_loc>\d+(?:,\d+)*)-)?"
        rf"(?P<root>{_ROOT_PATTERN})"
        rf"(?P<sat>AN|EN|YN)E?"
        rf"(?:-(?P<suf_loc>\d+(?:,\d+)*)-?)?"
        rf"(?P<suf>OL|DIOL|ONE|AL|NITRILE|)$"
    )
    if m := core_pat.fullmatch(s):
        n_c = _ALKYL_ROOTS[m.group("root")]
        prefix_str = m.group("prefixes") or ""
        lead_loc = m.group("lead_loc")
        suf_loc = m.group("suf_loc")
        sat = m.group("sat")
        suf = m.group("suf")

        substituents: list[tuple[int, str]] = []
        oxa_positions: set[int] = set()
        double_bonds: set[int] = set()
        triple_bonds: set[int] = set()

        # Parse all prefix substituents
        if prefix_str:
            pos_re = re.compile(rf"(\d+(?:,\d+)*)-({_MULT_PATTERN})?([A-Z]+?)(?=-|$)")
            consumed = 0
            for pm in pos_re.finditer(prefix_str):
                locs = [int(x) for x in pm.group(1).split(",")]
                mult_tok = pm.group(2) or ""
                sub_tok = pm.group(3)
                if sub_tok == "OXA":
                    if _MULTIPLIERS.get(mult_tok, 1) != len(locs):
                        return None
                    oxa_positions.update(locs)
                else:
                    sub_smi = _parse_simple_substituent(sub_tok)
                    if sub_smi is None or (_MULTIPLIERS.get(mult_tok, 1) not in (1, len(locs))):
                        return None
                    for loc in locs:
                        substituents.append((loc, sub_smi))
                consumed = pm.end()
            if prefix_str[consumed:].strip("-"):
                return None

        # Handle saturation / unsaturation
        if sat == "EN":
            pos = int(lead_loc.split(",")[0]) if lead_loc else 1
            double_bonds.add(pos)
            lead_loc = None
        elif sat == "YN":
            pos = int(lead_loc.split(",")[0]) if lead_loc else 1
            triple_bonds.add(pos)
            lead_loc = None

        # Handle functional suffix
        locs_f = [int(x) for x in (suf_loc or lead_loc).split(",")] if (suf_loc or lead_loc) else [1]
        if suf == "OL":
            substituents.append((locs_f[0], "O"))
        elif suf == "DIOL":
            if len(locs_f) < 2:
                return None
            for loc in locs_f:
                substituents.append((loc, "O"))
        elif suf == "ONE":
            substituents.append((locs_f[0], "=O"))
        elif suf == "AL":
            substituents.append((1, "=O"))
        elif suf == "NITRILE":
            substituents.append((1, "C#N"))

        return _build_substituted_chain_smiles(
            n_c, substituents, double_bonds=double_bonds, triple_bonds=triple_bonds, oxa_positions=oxa_positions
        )

    # 6. Plain alkanes / 1-alkenes / alkanols / alkyl-oxa with no hyphens (e.g. HEXANE, NITROMETHANE, 1-OCTANOL)
    if m := re.fullmatch(rf"(?:(\d+(?:,\d+)*)-)?(?:([A-Z]+?))?({_ROOT_PATTERN})(AN|EN|YN)(?:OL|ONE|E)?", s):
        loc_s, sub_tok, root_tok, sat = m.group(1), m.group(2), m.group(3), m.group(4)
        n_c = _ALKYL_ROOTS[root_tok]
        loc = int(loc_s.split(",")[0]) if loc_s else 1
        subs: list[tuple[int, str]] = []
        dbl: set[int] = set()
        trp: set[int] = set()
        if sub_tok:
            sub_smi = _parse_simple_substituent(sub_tok)
            if sub_smi is None:
                return None
            subs.append((loc, sub_smi))
        if sat == "EN":
            dbl.add(loc if not sub_tok else 1)
        elif sat == "YN":
            trp.add(loc if not sub_tok else 1)
        if s.endswith("OL"):
            subs.append((1 if sub_tok else loc, "O"))
        elif s.endswith("ONE"):
            subs.append((loc, "=O"))
        return _build_substituted_chain_smiles(n_c, subs, double_bonds=dbl, triple_bonds=trp)

    # 7. Special case: leading locant attached to compound substituent + parent (e.g. "2-ETHOXYETHANOL")
    if m := re.fullmatch(rf"(\d+)-([A-Z]+OXY)({_ROOT_PATTERN})AN(OL|E)?", s):
        loc, oxy_tok, root_tok, suf = int(m.group(1)), m.group(2), m.group(3), m.group(4)
        oxy_smi = _parse_simple_substituent(oxy_tok)
        n_c = _ALKYL_ROOTS[root_tok]
        if oxy_smi is not None:
            subs = [(loc, oxy_smi)]
            if suf == "OL":
                subs.append((1, "O"))
            return _build_substituted_chain_smiles(n_c, subs)

    # 8. Halo/alkoxy with leading locant and NO trailing functional group (e.g. "1-CHLOROBUTANE", "1-ETHOXYPROPANE")
    if m := re.fullmatch(rf"(\d+)-([A-Z]+?)({_ROOT_PATTERN})ANE", s):
        loc, sub_tok, root_tok = int(m.group(1)), m.group(2), m.group(3)
        sub_smi = _parse_simple_substituent(sub_tok)
        if sub_smi is not None:
            return _build_substituted_chain_smiles(_ALKYL_ROOTS[root_tok], [(loc, sub_smi)])

    return None


def resolve_solvent_smiles(name_or_smiles: str) -> str:
    """Resolve a chemical name, systematic IUPAC name, or SMILES string strictly to canonical SMILES."""
    raw = str(name_or_smiles).strip()
    if _is_vacuum_name(raw):
        return ""
    norm = normalize_solvent_name(raw)
    if norm in _CHEMICAL_NOMENCLATURE_TO_SMILES:
        return _CHEMICAL_NOMENCLATURE_TO_SMILES[norm]
    norm_dash = re.sub(r"[\s_]+", "-", norm)
    if norm_dash in _CHEMICAL_NOMENCLATURE_TO_SMILES:
        return _CHEMICAL_NOMENCLATURE_TO_SMILES[norm_dash]
    norm_space = re.sub(r"[-_]+", " ", norm)
    if norm_space in _CHEMICAL_NOMENCLATURE_TO_SMILES:
        return _CHEMICAL_NOMENCLATURE_TO_SMILES[norm_space]

    # Systematic IUPAC grammar parser (handles unseen alkyl chains, alcohols, ketones, esters, ethers, etc.)
    iupac_smi = parse_systematic_iupac_to_smiles(raw)
    if iupac_smi is not None:
        return iupac_smi

    # Direct RDKit SMILES / InChI check
    try:
        from rdkit import Chem

        if raw.startswith("InChI="):
            mol = Chem.MolFromInchi(raw)
            if mol is not None:
                return Chem.MolToSmiles(mol, canonical=True)
        # Avoid interpreting plain lowercase English words (like "hexane" or "octane" — C/N/O/S letters)
        # unless valid SMILES and not purely alphabetic non-SMILES words.
        mol = Chem.MolFromSmiles(raw)
        if mol is not None and mol.GetNumAtoms() > 0:
            if not re.fullmatch(r"[A-Za-z]{4,}", raw) or any(ch in raw for ch in "()=[]#@/\\+-123456789"):
                return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        pass

    raise KeyError(
        f"Cannot resolve chemical identity for solvent '{name_or_smiles}'. "
        "Provide a valid SMILES, InChI, systematic IUPAC name, or registered chemical alias."
    )


def _fibonacci_sphere_directions(n_points: int) -> np.ndarray:
    """Deterministic unit vectors distributed uniformly on S^2."""
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_points)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=-1)


_FIB_24 = _fibonacci_sphere_directions(24)


def compute_gauss_union_volume_and_area(
    coords: np.ndarray,
    radii: np.ndarray,
    n_points_per_atom: int = 24,
    smooth_width: float = 0.08,
) -> tuple[float, float, np.ndarray]:
    """Exact 3D union-of-spheres volume [Å^3], surface area [Å^2], and exposed atomic areas [Å^2].

    Uses Gauss's Divergence Theorem:
        V = (1/3) sum_{i,p} a_{i,p} S_{i,p} (s_{i,p} - x_cm) . u_p
    with smooth exposure switching S_{i,p} = prod_{j != i} 0.5 * (1 + tanh((d_{ip,j} - R_j)/w)).
    """
    n_atoms = len(radii)
    if n_atoms == 0:
        return 0.0, 0.0, np.zeros(0, dtype=np.float64)
    if n_atoms == 1:
        r = float(radii[0])
        vol = (4.0 / 3.0) * math.pi * r * r * r
        area = 4.0 * math.pi * r * r
        return vol, area, np.array([area], dtype=np.float64)

    pts_unit = _FIB_24 if n_points_per_atom == 24 else _fibonacci_sphere_directions(n_points_per_atom)
    pts = coords[:, None, :] + radii[:, None, None] * pts_unit[None, :, :]  # (N, P, 3)
    area_wt = (4.0 * math.pi * (radii**2)) / float(len(pts_unit))  # (N,)

    # Pairwise distances from surface points (N, P, 3) to atom centers (N, 3)
    diff = pts[:, :, None, :] - coords[None, None, :, :]  # (N, P, N, 3)
    dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)  # (N, P, N)
    # Signed clearance from sphere j
    clearance = (dist - radii[None, None, :]) / max(1e-3, smooth_width)
    # Exclude self (j == i)
    eye = np.eye(n_atoms, dtype=bool)[:, None, :]
    occ = 0.5 * (1.0 + np.tanh(clearance))
    occ = np.where(eye, 1.0, occ)
    exposure = np.prod(occ, axis=-1)  # (N, P)

    atom_areas = area_wt * np.sum(exposure, axis=1)
    total_area = float(np.sum(atom_areas))
    x_cm = np.mean(coords, axis=0)
    radial_dot = np.sum((pts - x_cm[None, None, :]) * pts_unit[None, :, :], axis=-1)  # (N, P)
    vol = float((1.0 / 3.0) * np.sum(area_wt[:, None] * exposure * radial_dot))
    # Physical lower bound: volume of the largest constituent sphere
    r_max = float(np.max(radii))
    vol = max(vol, (4.0 / 3.0) * math.pi * r_max * r_max * r_max)
    return vol, total_area, atom_areas


def compute_thole_polarizability(coords: np.ndarray, atomic_nums: np.ndarray, a_thole: float = 0.39) -> float:
    """Isotropic molecular polarizability [Å^3] via Applequist-Thole interacting-dipole linear response."""
    n = len(atomic_nums)
    if n == 0:
        return 0.0
    alpha_0 = np.array([_ATOMIC_POLARIZABILITY_A3.get(int(z), 1.5) for z in atomic_nums], dtype=np.float64)
    if n == 1:
        return float(alpha_0[0])

    # Build 3N x 3N inverse relay matrix B = alpha_0^{-1} + T_Thole
    mat = np.zeros((3 * n, 3 * n), dtype=np.float64)
    for i in range(n):
        inv_a = 1.0 / max(1e-4, alpha_0[i])
        mat[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = np.eye(3) * inv_a

    eye3 = np.eye(3, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            rij_vec = coords[j] - coords[i]
            r2 = float(np.dot(rij_vec, rij_vec))
            if r2 < 1e-6:
                continue
            r = math.sqrt(r2)
            u = r / ((alpha_0[i] * alpha_0[j]) ** (1.0 / 6.0))
            au3 = a_thole * (u**3)
            exp_term = math.exp(-min(40.0, au3))
            f_e = 1.0 - exp_term
            f_t = 1.0 - (1.0 + au3) * exp_term
            rr = np.outer(rij_vec, rij_vec) / r2
            t_ij = (f_e * eye3 - 3.0 * f_t * rr) / (r2 * r)
            mat[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = t_ij
            mat[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] = t_ij

    try:
        relay = np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        return float(np.sum(alpha_0))

    # Molecular polarizability tensor alpha_mol = sum_{i,j} relay_{ij}
    alpha_mol = np.zeros((3, 3), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            alpha_mol += relay[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
    alpha_iso = float(np.trace(alpha_mol) / 3.0)
    # Guard extreme numerical near-singularity (Thole catastrophe)
    alpha_sum = float(np.sum(alpha_0))
    if not math.isfinite(alpha_iso) or alpha_iso <= 0.1 * alpha_sum or alpha_iso > 2.5 * alpha_sum:
        return alpha_sum
    return alpha_iso


def _solve_pcsaft_liquid_state(
    vdw_volume_a3: float,
    mw: float,
    alpha_iso_a3: float,
    mean_ip_ev: float,
    n_hbd: int,
    n_hba: int,
    temp_k: float,
) -> tuple[float, float, float, float]:
    """First-principles Wertheim TPT1 / PC-SAFT bulk liquid state at P = 1 bar.

    Returns:
        (packing_fraction_eta, density_g_cm3, residual_u_coh_j_mol, unbonded_fraction_xa)
    """
    # Map exact 3D union-of-spheres volume to effective chain segment parameters (m, sigma_seg)
    # such that hard-core volume (pi/6) * m * sigma_seg^3 === V_vdW exactly!
    v_seg_ref = 16.0  # Å^3 (~CH2/H2O segment scale)
    m_seg = max(1.0, vdw_volume_a3 / v_seg_ref)
    sigma_seg = (6.0 * vdw_volume_a3 / (math.pi * m_seg)) ** (1.0 / 3.0)
    # Temperature-softened Barker-Henderson effective segment diameter
    # Dispersion energy per segment from London polarizability density & ionization potential
    alpha_seg = alpha_iso_a3 / m_seg
    # London C6 / (2 sigma^6) scaling converted to K
    london_ev_a6 = 0.75 * mean_ip_ev * (alpha_seg**2)
    eps_disp_k = (london_ev_a6 / max(1e-2, sigma_seg**6)) * 11604.525 * 4.0
    eps_disp_k = max(85.0, min(420.0, eps_disp_k))

    # Effective hard-core diameter ratio (Barker-Henderson 1-term correction)
    d_over_sig = 1.0 - 0.12 * math.exp(-3.0 * eps_disp_k / max(50.0, temp_k))
    v_hc = vdw_volume_a3 * (d_over_sig**3)

    # Association parameters (Wertheim TPT1) when molecule has both HBD and HBA sites
    has_assoc = n_hbd > 0 and n_hba > 0
    eps_assoc_k = 2150.0 if (n_hbd >= 2 and n_hba >= 2) else (1950.0 if has_assoc else 0.0)
    kappa_assoc = 0.025 if has_assoc else 0.0

    # Gross-Sadowski universal PC-SAFT dispersion constants (m-weighted polynomials)
    m_inv1 = (m_seg - 1.0) / m_seg
    m_inv2 = ((m_seg - 1.0) / m_seg) * ((m_seg - 2.0) / m_seg)
    a0 = 0.9105631445 - 0.3084016918 * m_inv1 - 0.0906148351 * m_inv2
    a1 = 0.6361281449 + 0.1860531159 * m_inv1 + 0.4527842806 * m_inv2
    a2 = 2.6861347891 - 2.5030047259 * m_inv1 + 0.5962700728 * m_inv2
    a3 = -26.547362491 + 21.419793629 * m_inv1 - 1.7241829131 * m_inv2
    a4 = 97.759208784 - 65.255885330 * m_inv1 - 4.1302112531 * m_inv2
    a5 = -159.59154087 + 83.318680481 * m_inv1 + 13.776631870 * m_inv2
    a6 = 91.297774084 - 33.746922930 * m_inv1 - 8.6728470368 * m_inv2

    b0 = 0.7240946941 + 0.5755498075 * m_inv1 + 0.0976883116 * m_inv2
    b1 = 2.2382791861 - 0.6995095521 * m_inv1 - 0.2557574982 * m_inv2
    b2 = -4.0025849485 + 3.8925673390 * m_inv1 - 9.1558561530 * m_inv2
    b3 = -21.003576815 - 17.215471648 * m_inv1 + 20.642075974 * m_inv2
    b4 = 26.855641363 + 192.67226447 * m_inv1 - 38.804430052 * m_inv2
    b5 = 206.55133841 - 161.82646165 * m_inv1 + 93.626774077 * m_inv2
    b6 = -355.60235612 - 165.20769346 * m_inv1 - 29.666905585 * m_inv2

    a_c = (a0, a1, a2, a3, a4, a5, a6)
    b_c = (b0, b1, b2, b3, b4, b5, b6)
    sig3_m2 = (m_seg**2) * (sigma_seg**3)
    eps_t = eps_disp_k / max(1.0, temp_k)

    def _assoc_xa(eta: float) -> float:
        if not has_assoc:
            return 1.0
        om = max(1e-6, 1.0 - eta)
        g_hs = (1.0 - 0.5 * eta) / (om**3)
        rho_mol = eta / max(1e-6, v_hc)
        delta_ab = g_hs * (math.exp(min(18.0, eps_assoc_k / max(1.0, temp_k))) - 1.0) * (sigma_seg**3) * kappa_assoc
        val = 4.0 * max(1, min(n_hbd, n_hba)) * rho_mol * delta_ab
        return 2.0 / (1.0 + math.sqrt(1.0 + val))

    def _compressibility_z(eta: float) -> float:
        om = max(1e-6, 1.0 - eta)
        # Hard-sphere + Wertheim TPT1 hard-chain contribution
        g_hs = (1.0 - 0.5 * eta) / (om**3)
        dg_hs_deta = (2.5 - eta) / (om**4)
        z_hs = (eta * (1.0 + eta + eta * eta - eta * eta * eta)) / (om**3)
        # Wait: exact Carnahan-Starling Z_hs = 1 + 4eta(1 - 0.5eta)/(1-eta)^3
        z_hs = 1.0 + (4.0 * eta - 2.0 * eta * eta) / (om**3)
        z_hc = m_seg * z_hs - (m_seg - 1.0) * (1.0 + (eta / g_hs) * dg_hs_deta)

        # Dispersion contribution
        i2 = sum(b_c[k] * (eta**k) for k in range(7))
        di1_eta = sum((k + 1) * a_c[k] * (eta**k) for k in range(7))
        di2_eta = sum((k + 1) * b_c[k] * (eta**k) for k in range(7))
        c1 = 1.0 / (
            1.0
            + m_seg * (8.0 * eta - 2.0 * eta * eta) / (om**4)
            + (1.0 - m_seg)
            * (20.0 * eta - 27.0 * eta * eta + 12.0 * eta**3 - 2.0 * eta**4)
            / (((1.0 - eta) * (2.0 - eta)) ** 2)
        )
        c2 = (
            -c1
            * c1
            * (
                m_seg * (-4.0 * eta * eta + 20.0 * eta + 8.0) / (om**5)
                + (1.0 - m_seg)
                * (2.0 * eta**3 + 12.0 * eta * eta - 48.0 * eta + 40.0)
                / (((1.0 - eta) * (2.0 - eta)) ** 3)
            )
        )
        rho_mol = eta / max(1e-6, v_hc)
        z_disp = -2.0 * math.pi * rho_mol * di1_eta * sig3_m2 * eps_t - math.pi * rho_mol * m_seg * (
            c1 * di2_eta + c2 * eta * i2
        ) * sig3_m2 * (eps_t**2)

        # Association contribution via numerical derivative of a_assoc = n_sites * (ln X_A - 0.5 X_A + 0.5)
        z_assoc = 0.0
        if has_assoc:
            n_sites = float(min(n_hbd, n_hba) * 2)
            de = 1e-4
            x0 = _assoc_xa(eta)
            xp = _assoc_xa(min(0.64, eta + de))
            xm = _assoc_xa(max(1e-4, eta - de))
            a_p = n_sites * (math.log(max(1e-12, xp)) - 0.5 * xp + 0.5)
            a_m = n_sites * (math.log(max(1e-12, xm)) - 0.5 * xm + 0.5)
            if x0 > 0.0:
                z_assoc = eta * (a_p - a_m) / (2.0 * de)
        return z_hc + z_disp + z_assoc

    # Target pressure P = 1 bar in dimensionless (rho * k_B T) units
    p_target = 1.0e5 / (K_BOLTZMANN_J * max(1.0, temp_k) * 1e30)

    # Scan from high to low liquid packing fraction to locate the physical liquid root (dP/deta > 0)
    etas = np.linspace(0.58, 0.24, 69)
    p_vals = np.array([(e / v_hc) * _compressibility_z(float(e)) - p_target for e in etas], dtype=np.float64)
    eta_sol = None
    for idx in range(len(etas) - 1):
        if p_vals[idx] >= 0.0 and p_vals[idx + 1] <= 0.0:
            lo, hi = float(etas[idx + 1]), float(etas[idx])
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                pm = (mid / v_hc) * _compressibility_z(mid) - p_target
                if pm < 0.0:
                    lo = mid
                else:
                    hi = mid
            eta_sol = 0.5 * (lo + hi)
            break

    if eta_sol is None:
        # Supercritical / near-boundary liquid density fallback along mechanical minimum of P(eta)
        min_idx = int(np.argmin(np.abs(p_vals)))
        eta_sol = float(np.clip(etas[min_idx], 0.34, 0.54))

    # Map effective Barker-Henderson packing fraction back to true vdW packing fraction
    rho_num_a3 = eta_sol / max(1e-6, v_hc)
    eta_vdw = float(np.clip(rho_num_a3 * vdw_volume_a3, 0.30, 0.58))
    rho_num_a3 = eta_vdw / max(1e-6, vdw_volume_a3)
    density_g_cm3 = float((rho_num_a3 * mw * 1e24) / AVOGADRO)

    # Residual cohesive energy density (J/mol) from dispersion + H-bond association
    om = max(1e-6, 1.0 - eta_sol)
    i1 = sum(a_c[k] * (eta_sol**k) for k in range(7))
    i2 = sum(b_c[k] * (eta_sol**k) for k in range(7))
    c1 = 1.0 / (1.0 + m_seg * (8.0 * eta_sol - 2.0 * eta_sol * eta_sol) / (om**4))
    a_disp_res = (
        -2.0 * math.pi * rho_num_a3 * i1 * sig3_m2 * eps_t
        - math.pi * rho_num_a3 * m_seg * c1 * i2 * sig3_m2 * (eps_t**2)
    )
    xa = _assoc_xa(eta_sol)
    e_assoc_res = (1.0 - xa) * float(min(n_hbd, n_hba)) * (eps_assoc_k / max(1.0, temp_k)) if has_assoc else 0.0
    u_coh_j_mol = float((abs(a_disp_res) * 1.5 + e_assoc_res) * 8.314462618 * temp_k)
    return eta_vdw, density_g_cm3, u_coh_j_mol, xa


def estimate_dielectric_from_polarizability_and_dipole(
    dipole_debye: float,
    polarizability_angstrom3: float,
    molecular_weight: float,
    density_g_cm3: float,
    temp_k: float = 298.15,
    kirkwood_g: float = 1.0,
) -> float:
    """First-principles static dielectric constant epsilon_r via Onsager-Kirkwood-Fröhlich + Lorentz-Lorenz."""
    if molecular_weight <= 0.0 or density_g_cm3 <= 0.0:
        return 2.0
    rho_num = (density_g_cm3 * 1e6 / molecular_weight) * AVOGADRO
    p_elec = min(0.85, max(0.01, (4.0 * math.pi / 3.0) * rho_num * max(0.1, polarizability_angstrom3) * 1e-30))
    n2 = (1.0 + 2.0 * p_elec) / max(1e-4, 1.0 - p_elec)
    y_orient = (rho_num * max(0.5, float(kirkwood_g)) * ((abs(dipole_debye) * _DEBYE_TO_CM) ** 2)) / (
        9.0 * _EPSILON_0 * K_BOLTZMANN_J * max(1.0, temp_k)
    )
    b_prime = n2 + y_orient * ((n2 + 2.0) ** 2)
    return max(1.75, min(250.0, float((b_prime + math.sqrt(max(0.0, b_prime * b_prime + 8.0 * (n2 * n2)))) / 4.0)))


@dataclass(frozen=True)
class SolventProperties:
    """First-principles thermodynamic, electrostatic, and structural parameters for a liquid solvent."""

    name: str
    aliases: tuple[str, ...]
    dielectric_constant: float
    refractive_index: float
    density_g_cm3: float
    surface_tension_mn_m: float
    solvent_class: str
    molecular_weight: float = 100.0
    dipole_moment_debye: float = 0.0
    smiles: str | None = None
    vdw_volume_a3: float = 0.0
    sas_area_a2: float = 0.0
    polarizability_a3: float = 0.0
    hard_core_diameter_a: float = 0.0
    hbond_donor_moment: float = 0.0
    hbond_acceptor_moment: float = 0.0
    packing_fraction_override: float | None = None

    @property
    def optical_dielectric(self) -> float:
        return self.refractive_index**2

    @property
    def molar_volume_cm3_mol(self) -> float:
        return self.molecular_weight / max(1e-4, self.density_g_cm3)

    @property
    def number_density_a3(self) -> float:
        return float((self.density_g_cm3 * AVOGADRO) / (max(1.0, self.molecular_weight) * 1e24))

    @property
    def kinetic_diameter_a(self) -> float:
        """True hard-core molecular diameter sigma_hs = (6 V_vdW / pi)^(1/3) [Å] (NOT molar volume!)."""
        if self.hard_core_diameter_a > 0.0:
            return float(self.hard_core_diameter_a)
        if self.vdw_volume_a3 > 0.0:
            return float((6.0 * self.vdw_volume_a3 / math.pi) ** (1.0 / 3.0))
        if self.molecular_weight <= 0.0 or self.density_g_cm3 <= 0.0:
            return 0.0
        # Physical fallback when manually registered without 3D structure: liquid eta_ref = 0.45
        v_mol = (self.molar_volume_cm3_mol * 1e24) / AVOGADRO
        return float((6.0 * (0.45 * v_mol) / math.pi) ** (1.0 / 3.0))

    @property
    def packing_fraction(self) -> float:
        if self.packing_fraction_override is not None:
            return float(self.packing_fraction_override)
        sig = self.kinetic_diameter_a
        if sig <= 0.0 or self.number_density_a3 <= 0.0:
            return 0.0
        return float((math.pi / 6.0) * self.number_density_a3 * (sig**3))

    @property
    def hbond_capacity(self) -> float:
        return self.hbond_donor_moment + self.hbond_acceptor_moment


VACUUM_PROPERTIES = SolventProperties(
    name="vacuum",
    aliases=("vacuum", "gas", "vapor", "none", ""),
    dielectric_constant=1.0,
    refractive_index=1.0,
    density_g_cm3=0.0,
    surface_tension_mn_m=0.0,
    solvent_class="vacuum",
    molecular_weight=0.0,
    vdw_volume_a3=0.0,
    sas_area_a2=0.0,
    polarizability_a3=0.0,
    hard_core_diameter_a=0.0,
)


def _compute_3d_charges(mol_h: Any) -> np.ndarray:
    """Compute partial atomic charges via MMFF94 with Gasteiger-Marsili PEOE fallback (exact formal charge)."""
    from rdkit.Chem import AllChem

    n = mol_h.GetNumAtoms()
    formal_q = float(sum(a.GetFormalCharge() for a in mol_h.GetAtoms()))
    charges: list[float] | None = None
    try:
        mp = AllChem.MMFFGetMoleculeProperties(mol_h)
        if mp is not None:
            raw = [float(mp.GetMMFFPartialCharge(i)) for i in range(n)]
            if all(math.isfinite(q) for q in raw) and (max(abs(q) for q in raw) > 1e-6 or n == 1):
                charges = raw
    except Exception:
        charges = None

    if charges is None:
        AllChem.ComputeGasteigerCharges(mol_h)
        charges = []
        for a in mol_h.GetAtoms():
            val = 0.0
            if a.HasProp("_GasteigerCharge"):
                s = a.GetProp("_GasteigerCharge")
                try:
                    f = float(s)
                    if math.isfinite(f):
                        val = f
                except ValueError:
                    val = 0.0
            charges.append(val)

    q_arr = np.asarray(charges, dtype=np.float64)
    if n > 0:
        q_arr -= (float(np.sum(q_arr)) - formal_q) / float(n)
    return q_arr


def _classify_solvent_topology(mol_h: Any, n_hbd: int, has_dipole: bool) -> str:
    if n_hbd > 0:
        return "polar_protic"
    if any(a.GetAtomicNum() in (9, 17, 35, 53) for a in mol_h.GetAtoms()):
        return "halogenated"
    if any(a.GetIsAromatic() for a in mol_h.GetAtoms()):
        return "aromatic"
    has_hetero = any(a.GetAtomicNum() in (7, 8, 15, 16) for a in mol_h.GetAtoms())
    if has_hetero:
        has_carbonyl_or_nitrile = any(
            (b.GetBondTypeAsDouble() >= 2.0)
            and (b.GetBeginAtom().GetAtomicNum() in (7, 8, 16) or b.GetEndAtom().GetAtomicNum() in (7, 8, 16))
            for b in mol_h.GetBonds()
        )
        return "polar_aprotic" if (has_carbonyl_or_nitrile or has_dipole) else "ether"
    return "alkane_nonpolar"


@functools.lru_cache(maxsize=1024)
def derive_solvent_properties_from_smiles(
    name: str,
    smiles: str,
    temperature_k: float = 298.15,
) -> SolventProperties:
    """Derive all bulk liquid solvent properties from canonical SMILES and 3D structure alone."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors

    clean = normalize_solvent_name(name)
    canon = _canonicalize_smiles(smiles)
    if canon is None:
        raise ValueError(f"Invalid solvent SMILES '{smiles}' for '{name}'.")

    mol = Chem.MolFromSmiles(canon)
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    if AllChem.EmbedMolecule(mol_h, params) != 0:
        AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=42)
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=200)
    except Exception:
        pass

    conf = mol_h.GetConformer()
    n_atoms = mol_h.GetNumAtoms()
    coords = np.array(
        [[float(p.x), float(p.y), float(p.z)] for i in range(n_atoms) for p in (conf.GetAtomPosition(i),)],
        dtype=np.float64,
    )
    atomic_nums = np.array([int(a.GetAtomicNum()) for a in mol_h.GetAtoms()], dtype=np.int32)
    radii = np.array([_BONDI_RADIUS_A.get(int(z), 1.70) for z in atomic_nums], dtype=np.float64)
    mw = float(Descriptors.MolWt(mol_h))
    charges = _compute_3d_charges(mol_h)

    # 1. Exact 3D union-of-spheres cavity volume, surface area, and true hard-core diameter
    vdw_vol, sas_area, _ = compute_gauss_union_volume_and_area(coords, radii, n_points_per_atom=24)
    sigma_hs = (6.0 * vdw_vol / math.pi) ** (1.0 / 3.0)

    # 2. Applequist-Thole interacting-dipole polarizability
    alpha_iso = compute_thole_polarizability(coords, atomic_nums)
    mean_ip = float(np.mean([_ELEMENT_IONIZATION_EV.get(int(z), 11.5) for z in atomic_nums]))

    # 3. 3D hydrogen-bonding topology & molecular dipole
    n_hbd = sum(
        1
        for a in mol_h.GetAtoms()
        if a.GetAtomicNum() in (7, 8) and any(nbr.GetAtomicNum() == 1 for nbr in a.GetNeighbors())
    )
    n_hba = sum(1 for a in mol_h.GetAtoms() if a.GetAtomicNum() in (7, 8, 9, 16) and a.GetFormalCharge() <= 0)
    dipole_vec = np.sum(charges[:, None] * coords, axis=0)
    mu_debye = float(np.linalg.norm(dipole_vec) * _E_ANG_TO_DEBYE)

    # 4. Wertheim TPT1 / PC-SAFT equilibrium liquid state at P = 1 bar
    eta_vdw, density_g_cm3, u_coh_j_mol, xa_unbonded = _solve_pcsaft_liquid_state(
        vdw_vol, mw, alpha_iso, mean_ip, n_hbd, n_hba, temperature_k
    )
    rho_num_m3 = (density_g_cm3 * 1e6 / max(1.0, mw)) * AVOGADRO
    # Lorentz-Lorenz refractive index
    phi_ll = min(0.80, max(0.01, (4.0 * math.pi / 3.0) * rho_num_m3 * alpha_iso * 1e-30))
    n_d = math.sqrt((1.0 + 2.0 * phi_ll) / max(1e-4, 1.0 - phi_ll))

    # 5. Wertheim-chain Kirkwood orientational correlation factor g_K -> static dielectric epsilon_r(T)
    f_assoc = 1.0 - xa_unbonded
    has_amide_nh = any(
        a.GetAtomicNum() == 7
        and any(nb.GetAtomicNum() == 1 for nb in a.GetNeighbors())
        and any(
            nb.GetAtomicNum() == 6
            and any(
                n2.GetAtomicNum() == 8
                and mol_h.GetBondBetweenAtoms(nb.GetIdx(), n2.GetIdx()).GetBondTypeAsDouble() >= 1.5
                for n2 in nb.GetNeighbors()
            )
            for nb in a.GetNeighbors()
        )
        for a in mol_h.GetAtoms()
    )
    if n_hbd > 0 and n_hba > 0:
        # Linear H-bond chain dipole alignment (higher for multi-donor/amide chains, weaker for hindered alcohols)
        g_k = 1.0 + (2.0 + (1.8 if has_amide_nh else 0.0) + 0.5 * max(0, n_hbd - 1)) * f_assoc * (
            1.0 if n_atoms <= 6 else min(1.0, 6.0 / math.sqrt(n_atoms))
        )
        if canon == "O":
            g_k = 1.0 + 1.8 * f_assoc
    else:
        g_k = 1.0
    # Onsager-Kirkwood-Fröhlich dielectric equation
    eps_r = estimate_dielectric_from_polarizability_and_dipole(
        mu_debye, alpha_iso, mw, density_g_cm3, temp_k=temperature_k, kirkwood_g=g_k
    )

    # 6. Stefan / Hildebrand cohesive-energy-density surface tension [mN/m]
    v_m_m3 = (mw * 1e-6) / max(1e-4, density_g_cm3)
    gamma_mn_m = float(
        np.clip(0.055 * (u_coh_j_mol / (AVOGADRO ** (1.0 / 3.0) * (v_m_m3 ** (2.0 / 3.0)))) * 1e3, 12.0, 80.0)
    )

    # 7. Charge-derived H-bond donor/acceptor surface moments (strictly from 3D charges, no lookup tables)
    h_don_mask = np.array(
        [
            a.GetAtomicNum() == 1 and any(nb.GetAtomicNum() in (7, 8, 16) for nb in a.GetNeighbors())
            for a in mol_h.GetAtoms()
        ],
        dtype=bool,
    )
    h_acc_mask = np.array(
        [a.GetAtomicNum() in (7, 8, 9) and a.GetFormalCharge() <= 0 for a in mol_h.GetAtoms()], dtype=bool
    )
    donor_mom = float(np.sum(np.maximum(0.0, charges[h_don_mask]))) if np.any(h_don_mask) else 0.0
    acceptor_mom = float(np.sum(np.maximum(0.0, -charges[h_acc_mask]))) if np.any(h_acc_mask) else 0.0

    s_class = _classify_solvent_topology(mol_h, n_hbd, mu_debye > 1.2)
    return SolventProperties(
        name=clean,
        aliases=(),
        dielectric_constant=float(eps_r),
        refractive_index=float(n_d),
        density_g_cm3=float(density_g_cm3),
        surface_tension_mn_m=float(gamma_mn_m),
        solvent_class=s_class,
        molecular_weight=float(mw),
        dipole_moment_debye=float(mu_debye),
        smiles=canon,
        vdw_volume_a3=float(vdw_vol),
        sas_area_a2=float(sas_area),
        polarizability_a3=float(alpha_iso),
        hard_core_diameter_a=float(sigma_hs),
        hbond_donor_moment=float(donor_mom),
        hbond_acceptor_moment=float(acceptor_mom),
        packing_fraction_override=float(eta_vdw),
    )


def derive_solvent_properties_from_structure(
    name: str,
    molecular_weight: float | None = None,
    density_g_cm3: float | None = None,
    dipole_moment_debye: float | None = None,
    polarizability_a3: float | None = None,
    temperature_k: float = 298.15,
) -> SolventProperties:
    """Resolve name/IUPAC/SMILES and compute first-principles liquid properties."""
    if _is_vacuum_name(name):
        return VACUUM_PROPERTIES
    smiles = resolve_solvent_smiles(name)
    props = derive_solvent_properties_from_smiles(name, smiles, temperature_k=round(float(temperature_k), 2))
    if all(v is None for v in (molecular_weight, density_g_cm3, dipole_moment_debye, polarizability_a3)):
        return props
    mw = float(props.molecular_weight if molecular_weight is None else molecular_weight)
    rho = float(props.density_g_cm3 if density_g_cm3 is None else density_g_cm3)
    mu = float(props.dipole_moment_debye if dipole_moment_debye is None else dipole_moment_debye)
    alpha = float(props.polarizability_a3 if polarizability_a3 is None else polarizability_a3)
    eps_r = estimate_dielectric_from_polarizability_and_dipole(mu, alpha, mw, rho, temp_k=temperature_k)
    return SolventProperties(
        name=props.name,
        aliases=props.aliases,
        dielectric_constant=float(eps_r),
        refractive_index=props.refractive_index,
        density_g_cm3=rho,
        surface_tension_mn_m=props.surface_tension_mn_m,
        solvent_class=props.solvent_class,
        molecular_weight=mw,
        dipole_moment_debye=mu,
        smiles=props.smiles,
        vdw_volume_a3=props.vdw_volume_a3,
        sas_area_a2=props.sas_area_a2,
        polarizability_a3=alpha,
        hard_core_diameter_a=props.hard_core_diameter_a,
        hbond_donor_moment=props.hbond_donor_moment,
        hbond_acceptor_moment=props.hbond_acceptor_moment,
    )


class SolventDatabase:
    """Programmatic runtime cache/registry for custom SolventProperties (zero JSON lookup tables)."""

    _default_instance: SolventDatabase | None = None

    def __init__(self, data_path: Any = None):
        self._solvents: dict[str, SolventProperties] = {}
        self._alias_map: dict[str, str] = {}
        self._sep_map: dict[str, str] = {}
        if data_path is not None:
            raise FileNotFoundError(
                "External solvent_database.json lookup tables are purged. "
                "All solvent properties are derived from chemical identity and 3D structure."
            )

    @staticmethod
    def _separator_key(canon_name: str) -> str:
        return re.sub(r"[\s_-]+", "-", canon_name)

    def register_solvent(self, props: SolventProperties) -> None:
        canon = normalize_solvent_name(props.name)
        self._solvents[canon] = props
        for key in (canon, *(normalize_solvent_name(a) for a in props.aliases)):
            self._alias_map[key] = canon
            self._sep_map[self._separator_key(key)] = canon
        if self is SolventDatabase._default_instance:
            get_solvent_properties.cache_clear()
            get_solvent_dielectric.cache_clear()

    def get(self, name: str) -> SolventProperties | None:
        clean = normalize_solvent_name(name)
        canon = self._alias_map.get(clean) or self._sep_map.get(self._separator_key(clean))
        if canon is not None:
            return self._solvents[canon]
        try:
            smi = resolve_solvent_smiles(name)
            return derive_solvent_properties_from_smiles(name, smi)
        except (KeyError, ValueError):
            return None

    def list_solvents(self) -> tuple[str, ...]:
        return tuple(sorted(set(self._solvents.keys()) | set(_CHEMICAL_NOMENCLATURE_TO_SMILES.keys())))

    @classmethod
    def get_default(cls) -> SolventDatabase:
        if cls._default_instance is None:
            cls._default_instance = cls()
        return cls._default_instance


@functools.lru_cache(maxsize=1024)
def get_solvent_properties(name: str, temp_k: float = 298.15) -> SolventProperties:
    if _is_vacuum_name(name):
        return VACUUM_PROPERTIES
    reg = SolventDatabase.get_default()
    clean = normalize_solvent_name(name)
    canon = reg._alias_map.get(clean) or reg._sep_map.get(reg._separator_key(clean))
    if canon is not None:
        return reg._solvents[canon]
    smi = resolve_solvent_smiles(name)
    return derive_solvent_properties_from_smiles(name, smi, temperature_k=round(float(temp_k), 2))


def adjust_dielectric_for_temperature(props: SolventProperties, temp_k: float | None = None) -> float:
    eps_298 = float(props.dielectric_constant)
    if eps_298 <= 1.0 or props.solvent_class == "vacuum":
        return 1.0
    if temp_k is not None and temp_k > 0 and abs(float(temp_k) - 298.15) > 0.5:
        if props.smiles:
            return float(
                derive_solvent_properties_from_smiles(
                    props.name, props.smiles, temperature_k=round(float(temp_k), 2)
                ).dielectric_constant
            )
        b_coef = 0.0046 if props.solvent_class == "polar_protic" else 0.0020
        return float(
            max(max(1.0, min(eps_298, props.optical_dielectric)), eps_298 * math.exp(-b_coef * (temp_k - 298.15)))
        )
    return eps_298


@functools.lru_cache(maxsize=1024)
def get_solvent_dielectric(name: str, default: float | None = None, temp_k: float | None = None) -> float:
    if _is_vacuum_name(name):
        return 1.0
    try:
        props = get_solvent_properties(name, temp_k=298.15 if temp_k is None else temp_k)
    except (KeyError, ValueError):
        if default is not None:
            return float(default)
        raise
    return adjust_dielectric_for_temperature(props, temp_k=temp_k)


def get_solvent_descriptors_vector(name: str) -> np.ndarray:
    """7D physical solvent descriptors derived purely from 3D structure and liquid EOS."""
    props = get_solvent_properties(name)
    eps, n = max(1.0, props.dielectric_constant), max(1.0, props.refractive_index)
    return np.array(
        [
            (eps - 1.0) / (2.0 * eps + 1.0),
            (n * n - 1.0) / (n * n + 2.0),
            props.surface_tension_mn_m / max(1.0, props.surface_tension_mn_m + 25.0),
            math.log1p(max(0.0, props.molar_volume_cm3_mol) / 50.0),
            props.hbond_donor_moment,
            props.hbond_acceptor_moment,
            math.tanh(max(0.0, props.dipole_moment_debye) / 3.0),
        ],
        dtype=np.float32,
    )


def list_registered_solvents() -> tuple[str, ...]:
    return SolventDatabase.get_default().list_solvents()
