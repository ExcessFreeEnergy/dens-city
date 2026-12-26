"""Consolidated unit tests for dens_city molecular thermo, forcefield parsing, solvents, and EOS/dispersion."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from dens_city.utils.materials import AtomSite, Material, MolecularBatch, parse_bond_order
from dens_city.utils.mol2 import (
    MaterialLoader,
    format_mol2,
    parse_atomic_number,
    parse_mol2_block,
    resolve_atom_ff_parameters,
)
from dens_city.utils.solvents import (
    SolventDatabase,
    SolventProperties,
    derive_solvent_properties_from_structure,
    estimate_dielectric_from_polarizability_and_dipole,
    get_solvent_descriptors_vector,
    get_solvent_dielectric,
    get_solvent_properties,
    normalize_solvent_name,
)
from dens_city.utils.thermo import (
    K_TO_KCAL,
    compute_bmcsl_cavity_free_energy,
    compute_bulk_pressure,
    compute_neat_liquid_self_association_correction,
    compute_nonpolar_solvation_kcal,
    compute_py_excess_mu,
    compute_wca_dispersion_integral,
    solve_bulk_density_from_chemical_potential,
    solve_bulk_density_from_pressure,
)


def test_mol2_roundtrip_atomic_numbers_ff_units_and_rotatable_bonds() -> None:
    """format_mol2/parse_mol2_block roundtrip, element/bond fallbacks, Ca/ca discrimination, and rotatable-bond BFS."""
    atoms = [
        ("O1", 0.0, 0.0, 0.0, "ow", -0.8476),
        ("H1", 0.8165, 0.0, 0.5774, "hw", 0.4238),
        ("H2", -0.8165, 0.0, 0.5774, "hw", 0.4238),
    ]
    text = format_mol2("roundtrip_water", atoms, [(1, 2, "1"), (1, 3, "1")], "unit test")
    parsed_atoms, parsed_bonds = parse_mol2_block(text)
    assert (
        len(parsed_atoms) == 3
        and parsed_bonds == [(0, 1, "1"), (0, 2, "1")]
        and parsed_atoms[0][5] == pytest.approx(-0.8476, abs=1e-6)
    )
    mat = MaterialLoader.from_mol2_string(text, identifier="roundtrip_water")
    assert mat.num_sites == 3 and mat.total_charge == pytest.approx(0.0, abs=1e-5) and mat.sites[0].atomic_number == 8

    assert (
        parse_atomic_number("Ca"),
        parse_atomic_number("ca"),
        parse_atomic_number("CA"),
        parse_atomic_number("As"),
        parse_atomic_number("Se"),
    ) == (20, 6, 6, 33, 34)
    assert resolve_atom_ff_parameters("custom", 6, {"custom": {"epsilon_kelvin": 200.0}})[1] == pytest.approx(
        200.0 * K_TO_KCAL, rel=1e-12
    )
    assert resolve_atom_ff_parameters("C_ALIAS", 6, {"c_alias": {"sigma": 3.85, "epsilon_k": 145.0}})[0] == 3.85
    assert parse_bond_order("unknown") == 1.0 and parse_bond_order("ar") == 1.5

    rw = Chem.RWMol()
    i0, i1 = rw.AddAtom(Chem.Atom(7)), rw.AddAtom(Chem.Atom(5))
    rw.AddBond(i0, i1, Chem.BondType.DATIVE)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(2)
    conf.SetAtomPosition(0, (0.0, 0.0, 0.0))
    conf.SetAtomPosition(1, (1.6, 0.0, 0.0))
    mol.AddConformer(conf, assignId=True)
    mat_dative = MaterialLoader.from_rdkit_mol(mol, identifier="nb_dative")
    assert (0, 1, "1") in mat_dative.bonds and all(bt == "1" for _, _, bt in mat_dative.bonds)

    def _co_charge(bond_type: str) -> float:
        c = AtomSite("C1", "c", 0.0, 0.0, 0.0, 0.0, 3.4, 0.2, 100.0, 12.011, atomic_number=6)
        o = AtomSite("O1", "o", 1.2, 0.0, 0.0, 0.0, 3.0, 0.2, 100.0, 15.999, atomic_number=8)
        return Material(
            "co", "co", "1D_ANGULAR", sites=[c, o], bonds=[(0, 1, bond_type)]
        ).compute_topological_base_charges()[0]

    assert _co_charge("unknown_type") == pytest.approx(_co_charge("1"), rel=1e-12)
    assert _co_charge("2") > _co_charge("ar") > _co_charge("1") > 0.0

    # No silent try/except: explicit RDKit SMILES check alongside benzene/argon
    assert MaterialLoader.load_material("benzene").num_rotatable_bonds == 0
    assert MaterialLoader.load_material("argon").num_rotatable_bonds == 0
    assert (
        MaterialLoader.from_smiles("OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)CO", identifier="sorbitol").num_rotatable_bonds
        == 5
    )
    assert (
        MaterialLoader.from_smiles(
            "OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O", identifier="glucose"
        ).num_rotatable_bonds
        == 1
    )


def test_single_source_eos_bmcsl_dispersion_and_neat_self_association() -> None:
    """EOS root solvers, PY chemical potential parity, BMCSL cavity, Lorentz-Lorenz dispersion, and neat H-bond correction."""
    methane = MaterialLoader.load_material("methane")
    assert methane.bulk_mu_ex == pytest.approx(
        compute_py_excess_mu(
            methane.bulk_density_a3,
            methane.effective_sigma,
            methane.temperature_k,
            epsilon_k=methane.effective_epsilon_k,
        ),
        rel=1e-12,
    )
    assert methane.compute_solvation_in_solvent(
        solvent_sigma=3.85, solvent_rho=0.0333, refractive_index=1.333, temp_k=298.15
    ) == pytest.approx(
        compute_nonpolar_solvation_kcal(
            methane.effective_sigma, methane.effective_epsilon_k, 3.85, 0.0333, 298.15, refractive_index=1.333
        ),
        rel=1e-12,
    )
    assert methane.compute_solvation_in_solvent(
        solvent_sigma=3.0, solvent_rho=0.03, refractive_index=1.501
    ) < methane.compute_solvation_in_solvent(solvent_sigma=3.0, solvent_rho=0.03, refractive_index=1.333)

    argon = MaterialLoader.load_material("argon")
    assert math.isclose(argon.bulk_mu, -8.0, rel_tol=1e-3) and math.isclose(argon.compute_bulk_mu(), -8.0, rel_tol=1e-3)
    rho_sol = solve_bulk_density_from_pressure(p_bar=100.0, temp_k=300.0, sigma=3.405, epsilon_k=119.8)
    mat_rho = MaterialLoader.load_material("argon", temperature_k=300.0, bulk_density_a3=rho_sol)
    assert math.isclose(
        rho_sol,
        solve_bulk_density_from_chemical_potential(
            mu_kbt=mat_rho.compute_bulk_mu(), temp_k=300.0, sigma=3.405, epsilon_k=119.8
        ),
        rel_tol=1e-2,
    )
    assert compute_bulk_pressure(0.015, 300.0, 3.4, 160.0) < compute_bulk_pressure(0.015, 300.0, 3.4, 80.0)
    assert compute_wca_dispersion_integral(3.4, 240.0) == pytest.approx(
        2.0 * compute_wca_dispersion_integral(3.4, 120.0), rel=1e-12
    )

    hex_p = get_solvent_properties("HEXADECANE")
    rho_hex = (hex_p.density_g_cm3 * 6.02214076e23) / (hex_p.molecular_weight * 1e24)
    dg_h2o = compute_bmcsl_cavity_free_energy(5.6, 2.8, 0.0333, 298.15)
    dg_hex = compute_bmcsl_cavity_free_energy(5.6, hex_p.kinetic_diameter_a, rho_hex, 298.15)
    assert 10.0 < dg_h2o < 20.0 and 3.0 < dg_hex < 9.0 and dg_h2o - dg_hex > 4.0

    assert -3.0 < compute_neat_liquid_self_association_correction("FORMAMIDE", "FORMAMIDE", 0.71, 0.48, 0.45) < -0.8
    assert compute_neat_liquid_self_association_correction("FORMAMIDE", "HEXANE", 0.0, 0.0, 0.40) == 0.0
    assert (
        compute_neat_liquid_self_association_correction(
            "4-methoxyphenol",
            "methanol",
            0.6,
            0.6,
            0.45,
            298.15,
            solute=MaterialLoader.from_smiles("COc1ccc(O)cc1", identifier="4-methoxyphenol"),
            solute_smiles="COc1ccc(O)cc1",
            solvent_smiles="CO",
        )
        == 0.0
    )


def test_solvent_registry_normalization_rdkit_derivation_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pure nomenclature AST audit, 149-solvent resolution, unseen IUPAC, PC-SAFT eta bounds, and dielectric ordering."""
    import ast

    solv_src = Path(__file__).resolve().parents[1] / "src" / "dens_city" / "utils" / "solvents.py"
    tree = ast.parse(solv_src.read_text(encoding="utf-8"))
    found_map = False
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "_CHEMICAL_NOMENCLATURE_TO_SMILES":
                found_map = True
                assert isinstance(node.value, ast.Dict)
                for k, v in zip(node.value.keys, node.value.values):
                    assert isinstance(k, ast.Constant) and isinstance(k.value, str)
                    assert isinstance(v, ast.Constant) and isinstance(v.value, str)
    assert found_map

    # Unlisted systematic IUPAC names never stored in glossary
    from dens_city.utils.solvents import resolve_solvent_smiles

    assert resolve_solvent_smiles("3-methylhexan-2-ol") == "CCCC(C)C(C)O"
    assert resolve_solvent_smiles("1-chlorononane") == "CCCCCCCCCCl"
    assert resolve_solvent_smiles("dipropyl ketone") == "CCCC(=O)CCC"

    # Physical liquid dielectric ordering & non-jammed packing fraction eta in [0.32, 0.58]
    w = get_solvent_properties("WATER")
    acn = get_solvent_properties("ACETONITRILE")
    thf = get_solvent_properties("TETRAHYDROFURAN")
    hx = get_solvent_properties("HEXANE")
    assert w.dielectric_constant > 55.0
    assert acn.dielectric_constant > 20.0
    assert thf.dielectric_constant > 5.0
    assert 1.6 <= hx.dielectric_constant <= 2.3
    for s_obj in (w, acn, thf, hx):
        assert 0.32 <= s_obj.packing_fraction <= 0.58

    assert normalize_solvent_name("(±)-2-BUTANOL") == "2-BUTANOL"
    assert get_solvent_properties("(\xb1)-2-BUTANOL").name == "2-BUTANOL"

    db_def = SolventDatabase.get_default()
    assert db_def.get("tert_butanol") is not None and db_def.get("tert_butanol").name == "TERT-BUTANOL"
    for bad_q in ("OCT", "ETHANOLAMINE", "NONEXISTENT_XYZ_FLUID"):
        assert db_def.get(bad_q) is None
    assert get_solvent_dielectric("vacuum", temp_k=250.0) == 1.0

    for s_name in ("water", "hexane", "ethanol", "benzene", "vacuum"):
        vec = get_solvent_descriptors_vector(s_name)
        assert vec.shape == (7,) and np.all(np.isfinite(vec)) and 0.0 <= vec[2] < 1.0

    assert estimate_dielectric_from_polarizability_and_dipole(1.85, 1.45, 18.015, 0.997, 298.15) > 20.0
    assert 1.75 <= estimate_dielectric_from_polarizability_and_dipole(0.0, 10.0, 100.0, 0.70, 298.15) <= 2.5
    # Density override uses uncorrelated Onsager limit (g_K=1 -> ~44.7 for liquid water)
    assert derive_solvent_properties_from_structure("O", density_g_cm3=1.0).dielectric_constant > 35.0
    # Density override uses uncorrelated Onsager limit (g_K=1 -> ~12.5 for ethanol; full Kirkwood is ~25.0)
    eth = derive_solvent_properties_from_structure("CCO", density_g_cm3=0.789)
    assert eth.dielectric_constant > 10.0 and eth.hbond_donor_moment > 0.0
    assert get_solvent_properties("ETHANOL").dielectric_constant > 20.0

    # Purged external JSON loader must raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="purged"):
        SolventDatabase(data_path=tmp_path / "solvent_database.json")

    # Cache invalidation on register_solvent and FORCEFIELD_JSON env swap
    novel = "CACHE_COHERENCE_TEST_FLUID_999"
    assert get_solvent_dielectric(novel, default=4.5) == 4.5
    db_def.register_solvent(
        SolventProperties(novel, ("CACHE_COHERENCE_ALIAS_999",), 88.8, 1.41, 1.05, 40.0, "polar_aprotic", 72.0)
    )
    assert get_solvent_properties(novel).dielectric_constant == pytest.approx(88.8)

    custom_ff = tmp_path / "custom_ff.json"
    custom_ff.write_text(
        json.dumps({"Ar": {"sigma_angstrom": 3.55, "epsilon_kelvin": 135.0, "mass_amu": 39.948}}), encoding="utf-8"
    )
    _ = MaterialLoader.get_forcefield_database()
    monkeypatch.setenv("FORCEFIELD_JSON", str(custom_ff))
    assert MaterialLoader.get_forcefield_database()["Ar"]["sigma_angstrom"] == pytest.approx(3.55)


def test_materials_discovery_coarse_grain_guards_and_no_freesolv_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Material discovery avoids bulk FreeSolv extraction, handles empty-site CG materials, and validates thermo args."""
    mats = MaterialLoader.list_available_materials()
    assert len(mats) >= 32
    loaded = [MaterialLoader.load_material(name) for name in mats[:15]]
    assert len({round(m.effective_sigma, 2) for m in loaded}) >= 6

    cg = Material("cg_bead", "cg_bead", "1D_SPHERICAL", sites=[], effective_sigma=3.4, effective_epsilon_k=120.0)
    batch = MolecularBatch.create_batch([cg], batch_size=4, target_n_particles=8)
    assert batch.num_active_materials == 1 and float(batch.atom_mask.numpy()[0, 0]) == 1.0
    with pytest.raises(ValueError, match="positive"):
        cg.compute_bulk_mu(T=0.0)
    with pytest.raises(ValueError, match="phase"):
        solve_bulk_density_from_pressure(1.0, 300.0, 3.4, 120.0, phase="supercritical")  # type: ignore[arg-type]

    calls: list[dict[str, object]] = []
    monkeypatch.setattr("dens_city.utils.mol2.TEST_DATA_DIR", tmp_path / "missing_dir")
    monkeypatch.setattr(
        "dens_city.utils.test_data_generator.generate_test_data", lambda *_a, **kw: calls.append(kw) or tmp_path
    )
    MaterialLoader.list_available_materials()
    assert calls and all(c.get("populate_entire_freesolv", False) is False for c in calls)
