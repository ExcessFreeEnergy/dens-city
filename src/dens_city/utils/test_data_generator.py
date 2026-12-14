"""
Test Data & Benchmark Molecular Dataset Generator.
Populates data/test_data/ with Tripos .mol2 structure files for benchmark fluids,
delegating FreeSolv/Solvatum extraction and population to `benchmark_dataset`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

from dens_city.runtime_helpers import atomic_copy_file, atomic_write_text
from dens_city.utils.benchmark_dataset import (
    extract_freesolv_mol2_archive,
    get_benchmark_dataset,
    resolve_external_roots,
    resolve_freesolv_dir,
)
from dens_city.utils.library_generator import generate_forcefield_database
from dens_city.utils.mol2 import format_mol2

_WH = math.radians(109.47 / 2.0)
_RSF = 1.5600

_STATIC_MOL_SPECS: dict[
    str, tuple[list[tuple[str, float, float, float, str, float]], list[tuple[int, int, str]], str]
] = {
    "water": (
        [
            ("O1", 0.0, 0.0, 0.0, "ow", -0.8476),
            ("H1", math.sin(_WH), 0.0, math.cos(_WH), "hw", 0.4238),
            ("H2", -math.sin(_WH), 0.0, math.cos(_WH), "hw", 0.4238),
        ],
        [(1, 2, "1"), (1, 3, "1")],
        "SPC/E Water model (dens-city)",
    ),
    "nitrogen": (
        [("N1", 0.0, 0.0, -0.55, "n1", 0.0), ("N2", 0.0, 0.0, 0.55, "n1", 0.0)],
        [(1, 2, "3")],
        "TraPPE Diatomic Nitrogen (N2)",
    ),
    "carbon_dioxide": (
        [("C1", 0.0, 0.0, 0.0, "c1", 0.7), ("O1", 0.0, 0.0, -1.16, "o", -0.35), ("O2", 0.0, 0.0, 1.16, "o", -0.35)],
        [(1, 2, "2"), (1, 3, "2")],
        "TraPPE Carbon Dioxide (CO2)",
    ),
    "argon": ([("Ar1", 0.0, 0.0, 0.0, "Ar", 0.0)], [], "Monoatomic Argon (Ar)"),
    "sodium_chloride": (
        [("Na1", 0.0, 0.0, -1.18, "Na", 1.0), ("Cl1", 0.0, 0.0, 1.18, "Cl", -1.0)],
        [(1, 2, "1")],
        "Sodium Chloride (NaCl) 1:1 RPM electrolyte",
    ),
    "calcium_chloride": (
        [("Ca1", 0.0, 0.0, 0.0, "Ca", 2.0), ("Cl1", 0.0, 0.0, -2.70, "Cl", -1.0), ("Cl2", 0.0, 0.0, 2.70, "Cl", -1.0)],
        [(1, 2, "1"), (1, 3, "1")],
        "Calcium Chloride (CaCl2) 2:1 electrolyte",
    ),
    "hydrogen_fluoride": (
        [("F1", 0.0, 0.0, 0.0, "f", -0.45), ("H1", 0.0, 0.0, 0.917, "ha", 0.45)],
        [(1, 2, "1")],
        "Hydrogen Fluoride (HF) 1D Associating fluid",
    ),
    "sulfur_hexafluoride": (
        [
            ("S1", 0.0, 0.0, 0.0, "s6", 1.5),
            ("F1", _RSF, 0.0, 0.0, "f", -0.25),
            ("F2", -_RSF, 0.0, 0.0, "f", -0.25),
            ("F3", 0.0, _RSF, 0.0, "f", -0.25),
            ("F4", 0.0, -_RSF, 0.0, "f", -0.25),
            ("F5", 0.0, 0.0, _RSF, "f", -0.25),
            ("F6", 0.0, 0.0, -_RSF, "f", -0.25),
        ],
        [(1, i, "1") for i in range(2, 8)],
        "Sulfur Hexafluoride (SF6) octahedral fluid",
    ),
    "hydrogen": (
        [("H1", 0.0, 0.0, -0.3707, "ha", 0.0), ("H2", 0.0, 0.0, 0.3707, "ha", 0.0)],
        [(1, 2, "1")],
        "Molecular Hydrogen (H2)",
    ),
    "colloidal_hard_sphere": ([("COL1", 0.0, 0.0, 0.0, "Col", 0.0)], [], "Large Colloidal Hard Sphere (D=15A)"),
}


def _static_builder(name: str) -> Callable[[], str]:
    atoms, bonds, comment = _STATIC_MOL_SPECS[name]
    return lambda: format_mol2(name, atoms, bonds, comment)


def _append_alkane_chain(
    atoms: list[tuple[str, float, float, float, str, float]],
    bonds: list[tuple[int, int, str]],
    n_carbons: int,
    *,
    along_z: bool,
    offset: float,
    q_first: float,
    q_mid: float,
    q_last: float,
    cap_first: bool,
    attach_from: Optional[int] = None,
) -> None:
    c_indices: list[int] = []
    for i in range(n_carbons):
        pos, alt = offset + i * 1.27, (0.44 if i % 2 == 0 else -0.44)
        x, y, z = (alt, 0.0, pos) if along_z else (pos, alt, 0.0)
        atoms.append((f"C{i + 1}", x, y, z, "c3", q_first if i == 0 else (q_last if i == n_carbons - 1 else q_mid)))
        c_indices.append(len(atoms))
        if i > 0:
            bonds.append((c_indices[i - 1], c_indices[i], "1"))
        elif attach_from is not None:
            bonds.append((attach_from, c_indices[0], "1"))
    for i, c_idx in enumerate(c_indices):
        pos, alt_h = offset + i * 1.27, (0.88 if i % 2 == 0 else -0.88)
        for s_idx, sign in enumerate((1.0, -1.0)):
            atoms.append(
                (
                    f"H{i * 2 + s_idx + 1}",
                    *((alt_h, sign * 0.89, pos) if along_z else (pos, alt_h, sign * 0.89)),
                    "hc",
                    0.06,
                )
            )
            bonds.append((c_idx, len(atoms), "1"))
        if i == 0 and cap_first:
            atoms.append(("H0", *((0.44, 0.0, pos - 1.09) if along_z else (pos - 1.09, 0.44, 0.0)), "hc", 0.06))
            bonds.append((c_idx, len(atoms), "1"))
        if i == n_carbons - 1:
            alt = 0.44 if i % 2 == 0 else -0.44
            atoms.append(
                (f"H{n_carbons * 2 + 1}", *((alt, 0.0, pos + 1.09) if along_z else (pos + 1.09, alt, 0.0)), "hc", 0.06)
            )
            bonds.append((c_idx, len(atoms), "1"))


def _build_polyethylene() -> str:
    atoms, bonds = [], []
    _append_alkane_chain(
        atoms, bonds, 20, along_z=False, offset=0.0, q_first=-0.18, q_mid=-0.12, q_last=-0.18, cap_first=True
    )
    return format_mol2("polyethylene", atoms, bonds, "Polyethylene oligomer (C20H42 eicosane chain)")


def _build_sds() -> str:
    atoms = [
        ("Na1", 0.0, 0.0, -3.2, "Na", 1.0),
        ("S1", 0.0, 0.0, -1.0, "s6", 1.24),
        ("O1", 1.4, 0.0, -1.3, "o", -0.65),
        ("O2", -0.7, 1.21, -1.3, "o", -0.65),
        ("O3", -0.7, -1.21, -1.3, "o", -0.65),
        ("O4", 0.0, 0.0, 0.6, "os", -0.45),
    ]
    bonds = [(2, 3, "2"), (2, 4, "2"), (2, 5, "1"), (2, 6, "1")]
    _append_alkane_chain(
        atoms,
        bonds,
        12,
        along_z=True,
        offset=1.80,
        q_first=0.04,
        q_mid=-0.12,
        q_last=-0.18,
        cap_first=False,
        attach_from=6,
    )
    return format_mol2("sds", atoms, bonds, "Sodium dodecyl sulfate (SDS) anionic surfactant")


def _append_phenyl_ring(
    atoms: list[tuple[str, float, float, float, str, float]],
    bonds: list[tuple[int, int, str]],
    ring: list[tuple[str, float, float, float, str, float]],
    attach: int,
) -> int:
    start = len(atoms) + 1
    atoms.extend(ring)
    bonds.append((attach, start, "1"))
    bonds.extend((start + i, start + (i + 1) % 6, "ar") for i in range(6))
    bonds.extend((start + c_off, start + h_off, "1") for c_off, h_off in ((1, 6), (2, 7), (4, 8), (5, 9)))
    return start + 3


def _build_5cb() -> str:
    atoms, bonds = [("N1", 0.0, 0.0, -7.0, "n1", -0.55), ("C1", 0.0, 0.0, -5.85, "c1", 0.35)], [(1, 2, "3")]
    p1 = _append_phenyl_ring(
        atoms,
        bonds,
        [
            ("C2", 0.0, 0.0, -4.45, "ca", 0.10),
            ("C3", 1.21, 0.0, -3.75, "ca", -0.13),
            ("C4", 1.21, 0.0, -2.35, "ca", -0.13),
            ("C5", 0.0, 0.0, -1.65, "ca", 0.02),
            ("C6", -1.21, 0.0, -2.35, "ca", -0.13),
            ("C7", -1.21, 0.0, -3.75, "ca", -0.13),
            ("H1", 2.14, 0.0, -4.28, "ha", 0.13),
            ("H2", 2.14, 0.0, -1.82, "ha", 0.13),
            ("H3", -2.14, 0.0, -1.82, "ha", 0.13),
            ("H4", -2.14, 0.0, -4.28, "ha", 0.13),
        ],
        2,
    )
    p2 = _append_phenyl_ring(
        atoms,
        bonds,
        [
            ("C8", 0.0, 0.0, -0.15, "ca", 0.02),
            ("C9", 1.05, 0.60, 0.55, "ca", -0.13),
            ("C10", 1.05, 0.60, 1.95, "ca", -0.13),
            ("C11", 0.0, 0.0, 2.65, "ca", 0.00),
            ("C12", -1.05, -0.60, 1.95, "ca", -0.13),
            ("C13", -1.05, -0.60, 0.55, "ca", -0.13),
            ("H5", 1.85, 1.07, 0.02, "ha", 0.13),
            ("H6", 1.85, 1.07, 2.48, "ha", 0.13),
            ("H7", -1.85, -1.07, 2.48, "ha", 0.13),
            ("H8", -1.85, -1.07, 0.02, "ha", 0.13),
        ],
        p1,
    )
    tail_c = [
        ("C14", 0.0, 0.0, 4.15, "c3", -0.06),
        ("C15", 1.25, 0.0, 4.95, "c3", -0.12),
        ("C16", 1.25, 0.0, 6.45, "c3", -0.12),
        ("C17", 2.50, 0.0, 7.25, "c3", -0.12),
        ("C18", 2.50, 0.0, 8.75, "c3", -0.18),
    ]
    t0 = len(atoms) + 1
    atoms.extend(tail_c)
    bonds.append((p2, t0, "1"))
    bonds.extend((t0 + i, t0 + i + 1, "1") for i in range(4))
    h_tail = [
        ("H9", -0.55, 0.89, 4.40, "hc", 0.06),
        ("H10", -0.55, -0.89, 4.40, "hc", 0.06),
        ("H11", 1.80, 0.89, 4.70, "hc", 0.06),
        ("H12", 1.80, -0.89, 4.70, "hc", 0.06),
        ("H13", 0.70, 0.89, 6.70, "hc", 0.06),
        ("H14", 0.70, -0.89, 6.70, "hc", 0.06),
        ("H15", 3.05, 0.89, 7.00, "hc", 0.06),
        ("H16", 3.05, -0.89, 7.00, "hc", 0.06),
        ("H17", 1.95, 0.89, 9.05, "hc", 0.06),
        ("H18", 1.95, -0.89, 9.05, "hc", 0.06),
        ("H19", 3.45, 0.00, 9.25, "hc", 0.06),
    ]
    h0 = len(atoms) + 1
    atoms.extend(h_tail)
    bonds.extend((t0 + i // 2 if i < 10 else t0 + 4, h0 + i, "1") for i in range(11))
    return format_mol2("5cb", atoms, bonds, "4-Cyano-4'-pentylbiphenyl (5CB) nematic liquid crystal")


BENCHMARK_MATERIALS: List[Tuple[str, str, Any, str]] = [
    ("Water", "generate", _static_builder("water"), "water.mol2"),
    ("Nitrogen", "generate", _static_builder("nitrogen"), "nitrogen.mol2"),
    ("Methane", "freesolv", "mobley_9055303.mol2", "methane.mol2"),
    ("Carbon dioxide", "generate", _static_builder("carbon_dioxide"), "carbon_dioxide.mol2"),
    ("Argon", "generate", _static_builder("argon"), "argon.mol2"),
    ("Sodium chloride", "generate", _static_builder("sodium_chloride"), "sodium_chloride.mol2"),
    ("Calcium chloride", "generate", _static_builder("calcium_chloride"), "calcium_chloride.mol2"),
    ("n-Decane", "freesolv", "mobley_2197088.mol2", "n_decane.mol2"),
    ("Neopentane", "freesolv", "mobley_1261349.mol2", "neopentane.mol2"),
    ("Polyethylene", "generate", _build_polyethylene, "polyethylene.mol2"),
    ("Methanol", "freesolv", "mobley_1636752.mol2", "methanol.mol2"),
    ("Ammonia", "freesolv", "mobley_5631798.mol2", "ammonia.mol2"),
    ("Hydrogen fluoride", "generate", _static_builder("hydrogen_fluoride"), "hydrogen_fluoride.mol2"),
    ("Benzene", "freesolv", "mobley_3053621.mol2", "benzene.mol2"),
    ("5CB (4-Cyano-4'-pentylbiphenyl)", "generate", _build_5cb, "5cb.mol2"),
    ("Sodium dodecyl sulfate (SDS)", "generate", _build_sds, "sodium_dodecyl_sulfate.mol2"),
    ("Sulfur hexafluoride", "generate", _static_builder("sulfur_hexafluoride"), "sulfur_hexafluoride.mol2"),
    ("Acetone", "freesolv", "mobley_3867265.mol2", "acetone.mol2"),
    ("Large colloidal hard sphere", "generate", _static_builder("colloidal_hard_sphere"), "colloidal_hard_sphere.mol2"),
    ("Hydrogen", "generate", _static_builder("hydrogen"), "hydrogen.mol2"),
    ("Ethanol", "freesolv", "mobley_2310185.mol2", "ethanol.mol2"),
    ("Acetic acid", "freesolv", "mobley_3034976.mol2", "acetic_acid.mol2"),
    ("Ethyl acetate", "freesolv", "mobley_6973347.mol2", "ethyl_acetate.mol2"),
    ("Diethyl ether", "freesolv", "mobley_1144156.mol2", "diethyl_ether.mol2"),
    ("Pyridine", "freesolv", "mobley_296847.mol2", "pyridine.mol2"),
    ("Chlorobenzene", "freesolv", "mobley_7608462.mol2", "chlorobenzene.mol2"),
    ("Chloroform", "freesolv", "mobley_2996632.mol2", "chloroform.mol2"),
    ("Acetonitrile", "freesolv", "mobley_7532833.mol2", "acetonitrile.mol2"),
    ("Phenol", "freesolv", "mobley_20524.mol2", "phenol.mol2"),
    ("Aniline", "freesolv", "mobley_4883284.mol2", "aniline.mol2"),
    ("Cyclohexane", "freesolv", "mobley_2689721.mol2", "cyclohexane.mol2"),
    ("Ethanethiol", "freesolv", "mobley_1800170.mol2", "ethanethiol.mol2"),
]


def verify_and_extract_freesolv(repo_root: Optional[Path] = None) -> Path:
    """Copy FreeSolv metadata files into data/ if absent and extract mol2files_gaff archive."""
    root = resolve_external_roots(repo_root)[0]
    data_dir, freesolv_dir = root / "data", resolve_freesolv_dir(repo_root)
    data_dir.mkdir(parents=True, exist_ok=True)
    if freesolv_dir.exists():
        for fname in ("database.json", "database.pickle", "database.txt", "iupac_to_cid.json", "smiles_to_cid.json"):
            if (src := freesolv_dir / fname).exists() and not (dst := data_dir / fname).exists():
                atomic_copy_file(src, dst)
    mol2_dir = extract_freesolv_mol2_archive(repo_root)
    return (
        mol2_dir
        if (mol2_dir.exists() and any(mol2_dir.glob("*.mol2")))
        else (freesolv_dir if (freesolv_dir / "database.pickle").exists() else data_dir)
    )


def generate_test_data(
    dest_dir: Optional[Path | str] = None,
    populate_entire_freesolv: bool = False,
    populate_entire_solvatum: bool = False,
    dataset: str = "freesolv",
    repo_root: Optional[Path] = None,
) -> Path:
    """Populate test data directory with core benchmark molecules, datasets, and force field files."""
    root = repo_root or Path.cwd()
    target_dir = Path(dest_dir) if dest_dir else root / "data" / "test_data"
    target_dir.mkdir(parents=True, exist_ok=True)
    is_solvatum = populate_entire_solvatum or (dataset or "freesolv").lower().strip() in ("solvatum", "all")
    freesolv_ds = get_benchmark_dataset("freesolv", repo_root=root)

    for _, src_type, src_val, out_filename in BENCHMARK_MATERIALS:
        out_path = target_dir / out_filename
        if src_type == "freesolv":
            if (src_path := freesolv_ds.find_material_file(Path(src_val).stem)) is not None:
                atomic_copy_file(src_path, out_path)
            else:
                print(f"Warning: FreeSolv file {src_val} not found for {out_filename}", file=sys.stderr)
        else:
            atomic_write_text(out_path, src_val())

    if populate_entire_freesolv:
        freesolv_ds.populate_test_data(target_dir)
    if is_solvatum:
        try:
            get_benchmark_dataset("solvatum", repo_root=root).populate_test_data(target_dir)
        except Exception as exc:
            print(f"Warning: Solvatum extraction encountered issue: {exc}", file=sys.stderr)

    generate_forcefield_database(target_dir)
    for src_solv in (
        Path(__file__).resolve().parent.parent / "data" / "solvent_database.json",
        root / "data" / "solvent_database.json",
    ):
        if src_solv.exists():
            if not (dst := target_dir / "solvent_database.json").exists():
                atomic_copy_file(src_solv, dst)
            break
    if populate_entire_freesolv:
        atomic_write_text(target_dir / ".hydrated.ok", "ok\n")
    return target_dir
