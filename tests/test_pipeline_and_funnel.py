"""Pipeline execution, AsyncBatchPrefetcher, library generator, and Generative Funnel tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from dens_city.swarm.funnel import detect_optimal_gpu_batch_size, run_generative_funnel
from dens_city.utils.benchmark_dataset import get_benchmark_dataset
from dens_city.utils.funnel_ranker import FunnelRanker
from dens_city.utils.library_generator import (
    assign_atom_type,
    embed_conformers,
    export_dataset,
    generate_library,
    load_spec,
)
from dens_city.utils.materials import AtomSite, Material
from dens_city.utils.mol2 import MaterialLoader
from dens_city.utils.pipeline import (
    AsyncArtifactWriter,
    AsyncBatchPrefetcher,
    MaterialPipelineResult,
    MaterialPipelineTask,
    PipelineStatus,
    _get_or_warm_solute_conformers,
    _resolve_solvent_and_pair_terms,
    execute_prepared_batch,
    process_material_task,
    write_xyz_trajectory,
)

SPECS_DIR = Path(__file__).resolve().parent / "data"
OLED_SPEC = SPECS_DIR / "conjugated_oled_semiconductors.yaml"
ELECTROLYTES_SPEC = SPECS_DIR / "fluorinated_battery_electrolytes.yaml"
DRUG_SPEC = SPECS_DIR / "sterically_hindered_drug_inhibitors.yaml"
SPONGE_SPEC = SPECS_DIR / "ultra_lightweight_aliphatic_sponges.yaml"
RESIN_SPEC = SPECS_DIR / "sacrificial_h_bond_toughness_resins.yaml"
ALL_SPECS = [OLED_SPEC, ELECTROLYTES_SPEC, DRUG_SPEC, SPONGE_SPEC, RESIN_SPEC]


@pytest.mark.gpu
def test_single_material_full_and_skip_bg_pipeline(tmp_path: Path) -> None:
    """End-to-end single-material full pipeline (cDFT + BG artifacts) and skip_bg cDFT-only mode."""
    water_dir = tmp_path / "run_water"
    res = process_material_task(
        MaterialPipelineTask(
            material_path_or_name="water",
            out_dir=str(water_dir),
            temperature_k=300.0,
            pressure_bar=1.0,
            grid=32,
            cdft_steps=8,
            bg_steps=4,
            bg_batch_size=8,
            bg_samples=4,
            skip_bg=False,
        )
    )
    assert res.status == PipelineStatus.SUCCESS.value
    assert res.num_sites == 3
    assert res.bulk_density_a3 > 0.0
    assert np.isfinite(res.wall_pressure_bar)
    assert np.isfinite(res.cdft_final_loss)
    assert res.bg_final_loss is not None and np.isfinite(res.bg_final_loss)

    mat_dir = water_dir / "water"
    rho = np.load(mat_dir / "density_profile.npy")
    assert len(rho) == 32 and np.all(np.isfinite(rho))
    assert (mat_dir / "density_profile.csv").exists()
    summary_text = (mat_dir / "cdft_summary.txt").read_text(encoding="utf-8")
    assert "Water" in summary_text or "water" in summary_text
    assert "Wall Contact Pressure" in summary_text
    xyz_lines = (mat_dir / "trajectory.xyz").read_text(encoding="utf-8").strip().splitlines()
    assert len(xyz_lines) == 4 * (2 + 3) and xyz_lines[0] == "3" and "O" in xyz_lines[2]
    weights_data = np.load(mat_dir / "flow_weights.npz")
    assert len(weights_data.files) > 0

    argon_dir = tmp_path / "run_argon"
    res_skip = process_material_task(
        MaterialPipelineTask(
            material_path_or_name="argon",
            out_dir=str(argon_dir),
            temperature_k=120.0,
            pressure_bar=1.0,
            grid=32,
            cdft_steps=8,
            skip_bg=True,
        )
    )
    assert res_skip.status == PipelineStatus.SUCCESS_CDFT_ONLY.value
    assert res_skip.num_sites == 1 and res_skip.bg_runtime_seconds == 0.0 and res_skip.bg_final_loss is None
    assert (argon_dir / "argon" / "density_profile.npy").exists()
    assert not (argon_dir / "argon" / "trajectory.xyz").exists()
    assert not (argon_dir / "argon" / "flow_weights.npz").exists()


def test_pipeline_invalid_material_and_xyz_writer(tmp_path: Path) -> None:
    """Missing material degrades gracefully and write_xyz_trajectory formats multi-frame files."""
    res = process_material_task(
        MaterialPipelineTask(material_path_or_name="non_existent_material_xyz_123.mol2", out_dir=str(tmp_path))
    )
    assert res.status in [PipelineStatus.FAILED_ERROR.value, PipelineStatus.SKIPPED_THERMO.value]
    assert res.error_message is not None

    out_file = tmp_path / "test.xyz"
    coords = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.1, 0.1, 0.1], [1.1, 0.1, 0.1], [0.1, 1.1, 0.1]],
        ],
        dtype=np.float32,
    )
    write_xyz_trajectory(str(out_file), coords, ["C1", "H2", "O3"], [-100.5, -98.2], material_name="TestMol")
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2 * (2 + 3) and lines[0] == "3" and "Energy: -100.5000" in lines[1]


@pytest.mark.gpu
def test_pipeline_solvatum_non_null_observables(tmp_path: Path) -> None:
    """Mixed Solvatum batch (noble gas + polyatomic organic) yields finite EGNN/GB observables."""
    ds = get_benchmark_dataset("solvatum")
    entries = ds.load_entries()
    poly_entries = [e for e in entries if (mat := ds.get_material(e.solute_id)) is not None and mat.num_sites >= 4][:1]
    test_entries = [entries[0], *poly_entries]
    tasks = [
        MaterialPipelineTask(
            material_path_or_name=f"{e.solute_id}_{e.solvent_name}",
            out_dir=str(tmp_path),
            material_obj=ds.get_material(e.solute_id),
            solvent_name=e.solvent_name,
            dielectric_constant=e.solvent_dielectric,
            formal_charge=0.0,
            solute_id=e.solute_id,
            solute_name=e.solute_name,
            energy_engine="auto",
            cdft_steps=3,
            bg_steps=2,
            bg_samples=4,
        )
        for e in test_entries
    ]
    prefetcher = AsyncBatchPrefetcher([tasks], batch_size=len(tasks), prefetch_depth=1, energy_engine="auto").start()
    try:
        results = execute_prepared_batch(next(prefetcher))
    finally:
        prefetcher.close()

    assert len(results) == len(test_entries)
    for r in results:
        assert r.status == "SUCCESS", f"Task failed for {r.material_name}: {r.error_message}"
        assert r.egnn_energy is not None and not math.isnan(r.egnn_energy)
        assert r.egnn_force_rms is not None and not math.isnan(r.egnn_force_rms)
        assert r.solvation_free_energy_kcal_mol is not None and not math.isnan(r.solvation_free_energy_kcal_mol)
        assert r.quantum_charges is not None and len(r.quantum_charges) == r.num_sites
        d = r.to_dict()
        assert d["egnn_energy"] is not None and d["egnn_force_rms"] is not None
    for r in results[1:]:
        assert r.num_sites >= 4 and r.born_solvation_kcal_mol is not None and abs(sum(r.quantum_charges)) < 1e-4


def test_async_prefetcher_streaming_lifecycle_and_cache_isolation(tmp_path: Path) -> None:
    """AsyncBatchPrefetcher streams chunks, enforces lifecycle guards, and isolates caches by species/sigma."""
    tasks = [
        MaterialPipelineTask(material_path_or_name=name, out_dir=str(tmp_path), cdft_steps=5, bg_steps=5, bg_samples=8)
        for name in ("argon", "water", "benzene")
    ]
    prefetcher = AsyncBatchPrefetcher(task_chunks=[tasks[:2], tasks[2:3]], batch_size=2, prefetch_depth=2).start()
    try:
        batches = list(prefetcher)
    finally:
        prefetcher.close()
    assert len(batches) == 2
    assert len(batches[0].tasks) == 2 and len(batches[0].loaded_materials) == 2 and batches[0].batch_size == 2
    assert len(batches[1].tasks) == 1 and len(batches[1].loaded_materials) == 1 and batches[1].batch_size == 2

    with pytest.raises(StopIteration):
        next(AsyncBatchPrefetcher(task_chunks=[], batch_size=2))
    p_closed = AsyncBatchPrefetcher(task_chunks=[], batch_size=2)
    p_closed.close()
    with pytest.raises(RuntimeError, match="closed"):
        p_closed.start()

    p = AsyncBatchPrefetcher(task_chunks=[tasks[:1]], batch_size=2).start()
    assert p.start() is p
    p.close()
    with pytest.raises(StopIteration):
        next(p)

    writer = AsyncArtifactWriter(enabled=True)
    writer.write_txt(str(tmp_path / "a.txt"), "hello")
    writer.flush()
    writer.close()
    writer.close()
    writer.write_txt(str(tmp_path / "b.txt"), "ignored_after_close")
    writer.flush()
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "hello"

    m_a = Material(
        "shared_name",
        "shared_name",
        "3D_MOLECULAR",
        sites=[
            AtomSite("O1", "ow", 0.0, 0.0, 0.0, -0.5, 3.1, 0.15, 78.0, 16.0, atomic_number=8),
            AtomSite("H1", "hw", 0.96, 0.0, 0.0, 0.5, 1.2, 0.02, 10.0, 1.0, atomic_number=1),
        ],
        effective_sigma=2.7,
        effective_epsilon_k=60.0,
    )
    m_b = Material(
        "shared_name",
        "shared_name",
        "3D_MOLECULAR",
        sites=[
            AtomSite("C1", "c3", 0.0, 0.0, 0.0, 0.0, 3.4, 0.24, 120.0, 12.0, atomic_number=6),
            AtomSite("C2", "c3", 1.54, 0.0, 0.0, 0.0, 3.4, 0.24, 120.0, 12.0, atomic_number=6),
        ],
        effective_sigma=3.9,
        effective_epsilon_k=150.0,
    )
    assert _get_or_warm_solute_conformers(m_a, s_fixed=4)[3] == [8, 1]
    assert _get_or_warm_solute_conformers(m_b, s_fixed=4)[3] == [6, 6]
    t_dummy = MaterialPipelineTask(material_path_or_name="shared_name", out_dir=".")
    _, _, _, vdw_a, _ = _resolve_solvent_and_pair_terms(m_a, t_dummy, "water", 298.15)
    _, _, _, vdw_b, _ = _resolve_solvent_and_pair_terms(m_b, t_dummy, "water", 298.15)
    assert vdw_a != vdw_b


@pytest.mark.gpu
def test_execute_prepared_batch_with_async_writer(tmp_path: Path) -> None:
    """execute_prepared_batch runs cDFT + BG on a prefetched batch and flushes artifacts via AsyncArtifactWriter."""
    tasks = [
        MaterialPipelineTask(material_path_or_name=m, out_dir=str(tmp_path), cdft_steps=4, bg_steps=2, bg_samples=4)
        for m in ("argon", "water")
    ]
    prefetcher = AsyncBatchPrefetcher(task_chunks=[tasks], batch_size=2).start()
    async_writer = AsyncArtifactWriter()
    try:
        results = execute_prepared_batch(next(prefetcher), async_writer=async_writer)
    finally:
        prefetcher.close()
        async_writer.flush()
        async_writer.close()

    assert len(results) == 2
    assert results[0].status == PipelineStatus.SUCCESS.value and results[0].num_sites == 1
    assert results[1].status == PipelineStatus.SUCCESS.value and results[1].num_sites == 3
    assert (tmp_path / "argon" / "trajectory.xyz").exists()
    assert (tmp_path / "water" / "density_profile.npy").exists()


def test_library_specs_and_2d_combinatorial_constraints() -> None:
    """All 5 YAML specs load cleanly and 2D library generation enforces tensor_limits per family."""
    for spec_path in ALL_SPECS:
        spec = load_spec(spec_path)
        assert {
            "group_name",
            "tensor_limits",
            "scaffolds",
            "building_blocks",
            "generation_spec",
            "rl_reward_targets",
        } <= set(spec)
        assert spec["scaffolds"] and spec["building_blocks"]

    oled_spec = load_spec(OLED_SPEC)
    oled_mols = generate_library(spec=oled_spec, target_count=20, seed=42, verbose=False)
    assert len(oled_mols) == 20
    assert len({Chem.MolToSmiles(m, canonical=True) for m in oled_mols}) == 20
    allowed_oled = set(oled_spec["tensor_limits"]["allowed_atomic_numbers"])
    for mol in oled_mols:
        total_sites = mol.GetNumAtoms() + sum(a.GetTotalNumHs() for a in mol.GetAtoms())
        assert total_sites <= oled_spec["tensor_limits"]["max_sites"]
        assert Descriptors.MolWt(mol) <= oled_spec["tensor_limits"]["max_molecular_weight"]
        assert all(a.GetAtomicNum() in allowed_oled for a in mol.GetAtoms())
        rings = sum(1 for r in mol.GetRingInfo().AtomRings() if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r))
        assert (
            oled_spec["tensor_limits"]["min_aromatic_rings"]
            <= rings
            <= oled_spec["tensor_limits"]["max_aromatic_rings"]
        )

    elec_spec = load_spec(ELECTROLYTES_SPEC)
    allowed_elec = set(elec_spec["tensor_limits"]["allowed_atomic_numbers"])
    for mol in generate_library(spec=elec_spec, target_count=20, seed=42, verbose=False):
        f_count = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)
        assert (
            elec_spec["tensor_limits"]["min_fluorine_count"]
            <= f_count
            <= elec_spec["tensor_limits"]["max_fluorine_count"]
        )
        assert Descriptors.MolWt(mol) <= elec_spec["tensor_limits"]["max_molecular_weight"]
        assert all(a.GetAtomicNum() in allowed_elec for a in mol.GetAtoms())

    drug_spec = load_spec(DRUG_SPEC)
    for mol in generate_library(spec=drug_spec, target_count=20, seed=2026, verbose=False):
        rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
        assert (
            drug_spec["tensor_limits"]["min_rotatable_bonds"]
            <= rot
            <= drug_spec["tensor_limits"]["max_rotatable_bonds"]
        )
        assert Descriptors.MolWt(mol) <= drug_spec["tensor_limits"]["max_molecular_weight"]


def test_library_3d_embedding_mol2_ingestion_and_nitrogen_typing(tmp_path: Path) -> None:
    """3D embedding + Gasteiger charges, Tripos .mol2 MaterialLoader ingestion, and N hybridization typing."""
    spec = load_spec(ELECTROLYTES_SPEC)
    mols_3d = embed_conformers(
        generate_library(spec=spec, target_count=3, seed=42, verbose=False), num_conformations=1, seed=42, verbose=False
    )
    assert len(mols_3d) == 3
    for mol_h in mols_3d:
        conf = mol_h.GetConformer(0)
        coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol_h.GetNumAtoms())])
        assert np.all(np.isfinite(coords)) and np.ptp(coords) > 0.5
        charges = [float(a.GetProp("_GasteigerCharge")) for a in mol_h.GetAtoms()]
        assert all(np.isfinite(q) for q in charges) and abs(sum(charges)) < 0.1

    out_dir = export_dataset(mols_3d, spec, tmp_path, name_prefix="test_mol", verbose=False)
    for req in ("library_manifest.json", "forcefield_parameters.json", "gaff.dat"):
        assert (out_dir / req).exists()
    mol2_files = list(out_dir.glob("*.mol2"))
    assert len(mol2_files) == 3
    for f in mol2_files:
        mat = MaterialLoader.load_material(str(f))
        assert (
            mat.name == f.stem
            and mat.num_sites > 0
            and mat.effective_sigma > 0.0
            and mat.bulk_density_a3 > 0.0
            and np.isfinite(mat.bulk_mu)
        )

    for smiles, expected_type in (("CC#N", "n1"), ("C=NC", "n"), ("CN", "n3")):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        n_atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 7]
        assert len(n_atoms) == 1 and assign_atom_type(n_atoms[0]) == expected_type


@pytest.mark.gpu
def test_cdft_pipeline_on_generated_molecule(tmp_path: Path) -> None:
    """Generated library molecule runs cleanly through dens-city cDFT screening."""
    spec = load_spec(ELECTROLYTES_SPEC)
    mols_3d = embed_conformers(
        generate_library(spec=spec, target_count=1, seed=42, verbose=False), num_conformations=1, seed=42, verbose=False
    )
    out_dir = export_dataset(mols_3d, spec, tmp_path / "data", name_prefix="e2e_mol", verbose=False)
    mol2_path = next(out_dir.glob("*.mol2"))

    res = process_material_task(
        MaterialPipelineTask(
            material_path_or_name=str(mol2_path),
            out_dir=str(tmp_path / "runs"),
            temperature_k=300.0,
            pressure_bar=1.0,
            grid=32,
            cdft_steps=10,
            skip_bg=True,
        )
    )
    assert res.status == PipelineStatus.SUCCESS_CDFT_ONLY.value
    assert res.num_sites == mols_3d[0].GetNumAtoms() and res.bulk_density_a3 > 0.0
    assert np.isfinite(res.wall_pressure_bar) and np.isfinite(res.cdft_final_loss)


@pytest.mark.gpu
def test_five_stage_generative_funnel_with_egnn_screening(tmp_path: Path) -> None:
    """All 5 stages of run_generative_funnel execute and export Stage 4 EGNN + Stage 5 Pareto/CSV/MD artifacts."""
    assert detect_optimal_gpu_batch_size(64) == 64 and detect_optimal_gpu_batch_size(None) in [32, 64, 128]
    res = run_generative_funnel(
        spec=OLED_SPEC,
        train_steps=20,
        num_candidates=4,
        batch_size=4,
        top_k=2,
        out_dir=tmp_path / "funnel_results",
        cdft_steps=3,
        bg_steps=2,
        bg_samples=4,
        lbfgs_steps=2,
        enable_egnn=True,
        egnn_relax_steps=2,
        egnn_batch_size=4,
        egnn_layers=1,
        num_envs=2,
        horizon=4,
        verbose=False,
    )
    ranked_cands = res["ranked_candidates"]
    assert len(ranked_cands) > 0
    for cand in ranked_cands:
        assert cand.name is not None and cand.molecular_weight > 0.0
        assert cand.egnn_energy is not None and not math.isnan(cand.egnn_energy) and cand.egnn_energy != 0.0
        assert cand.egnn_force_rms is not None and not math.isnan(cand.egnn_force_rms) and cand.egnn_force_rms > 0.0
        assert cand.funnel_score is not None and not math.isnan(cand.funnel_score)

    export_summary = res["export_summary"]
    assert len(list(Path(export_summary["mol2_dir"]).glob("*.mol2"))) > 0
    assert Path(export_summary["csv_path"]).exists() and Path(export_summary["report_path"]).exists()


def _success_result(name: str, p_wall: float, **kw: float) -> MaterialPipelineResult:
    return MaterialPipelineResult(
        material_name=name, status=PipelineStatus.SUCCESS.value, wall_pressure_bar=p_wall, **kw
    )


def test_funnel_ranker_pareto_sa_gate_dedup_and_contact_ratio(tmp_path: Path) -> None:
    """FunnelRanker scores U_EGNN/F_RMS, enforces Stage 5 SA gate, deduplicates by canonical SMILES, and uses contact_ratio."""
    ranker = FunnelRanker(
        target_spec={"min_wall_pressure_bar": 10.0, "max_solvation_kcal": -2.0, "max_molecular_weight": 800.0}
    )
    meta_pareto = [
        {"name": "cand_optimal", "rl_reward": 5.0, "p_wall": 25.0, "omega_solv": -3.5, "mw": 450.0, "num_atoms": 30},
        {"name": "cand_high_force", "rl_reward": 5.0, "p_wall": 25.0, "omega_solv": -3.5, "mw": 450.0, "num_atoms": 30},
        {
            "name": "cand_weak_wetting",
            "rl_reward": 2.0,
            "p_wall": 5.0,
            "omega_solv": -1.0,
            "mw": 300.0,
            "num_atoms": 20,
        },
    ]
    res_pareto = [
        _success_result(
            "cand_optimal",
            25.0,
            bg_log_likelihood=-50.0,
            bg_energy_mean=-100.0,
            bg_energy_var=5.0,
            egnn_energy=-250.0,
            egnn_force_rms=0.05,
        ),
        _success_result(
            "cand_high_force",
            25.0,
            bg_log_likelihood=-50.0,
            bg_energy_mean=-100.0,
            bg_energy_var=5.0,
            egnn_energy=-250.0,
            egnn_force_rms=15.0,
        ),
        _success_result(
            "cand_weak_wetting",
            5.0,
            bg_log_likelihood=-120.0,
            bg_energy_mean=50.0,
            bg_energy_var=20.0,
            egnn_energy=10.0,
            egnn_force_rms=2.0,
        ),
    ]
    ranked = ranker.rank_candidates(meta_pareto, res_pareto)
    assert [r.name for r in ranked][:2] == ["cand_optimal", "cand_high_force"] and ranked[0].is_pareto_optimal
    assert ranked[0].funnel_score > ranked[1].funnel_score
    assert ranker.export_results(ranked, out_dir=tmp_path / "pareto", top_k=2)["top_k_exported"] == 2
    assert "U_EGNN" in (tmp_path / "pareto" / "funnel_report.md").read_text(encoding="utf-8")

    # SA safety gate
    meta_sa = [
        {
            "name": "cand_easy",
            "smiles": "c1ccccc1",
            "rl_reward": 5.0,
            "p_wall": 25.0,
            "omega_solv": -3.5,
            "mw": 78.1,
            "num_atoms": 6,
        },
        {
            "name": "cand_hard",
            "smiles": "C12C3C4C1C5C2C3C45",
            "sa_score": 8.5,
            "rl_reward": 9.0,
            "p_wall": 30.0,
            "omega_solv": -4.0,
            "mw": 104.1,
            "num_atoms": 8,
        },
        {
            "name": "cand_borderline",
            "sa_score": 5.2,
            "rl_reward": 4.0,
            "p_wall": 20.0,
            "omega_solv": -2.5,
            "mw": 150.0,
            "num_atoms": 12,
        },
    ]
    res_sa = [_success_result(m["name"], m["p_wall"]) for m in meta_sa]
    ranker_sa = FunnelRanker(
        target_spec={
            "min_wall_pressure_bar": 10.0,
            "max_solvation_kcal": -2.0,
            "max_molecular_weight": 800.0,
            "max_sa_score": 6.0,
        },
        enable_sa_filter=True,
    )
    kept = ranker_sa.rank_candidates(meta_sa, res_sa)
    assert len(kept) == 2 and ranker_sa.last_num_dropped_sa == 1 and "cand_hard" not in [c.name for c in kept]
    assert next(c for c in kept if c.name == "cand_easy").sa_score < 3.0
    assert (
        len(FunnelRanker(target_spec=ranker_sa.target_spec, enable_sa_filter=False).rank_candidates(meta_sa, res_sa))
        == 3
    )
    ranker_sa.export_results(kept, out_dir=tmp_path / "sa", top_k=5)
    assert "SA Score" in (tmp_path / "sa" / "funnel_report.md").read_text(encoding="utf-8")
    assert "sa_score" in (tmp_path / "sa" / "funnel_summary.csv").read_text(encoding="utf-8")

    # Topological deduplication & contact_ratio scoring
    meta_dup = [
        {
            "name": f"cand_A_conf{i}",
            "smiles": "c1ccccc1",
            "rl_reward": 5.0 + 0.1 * i,
            "p_wall": 20.0,
            "omega_solv": -3.0,
            "mw": 78.1,
            "num_atoms": 6,
        }
        for i in range(5)
    ] + [
        {
            "name": "cand_B",
            "smiles": "c1ccncc1",
            "rl_reward": 4.5,
            "p_wall": 18.0,
            "omega_solv": -3.2,
            "mw": 79.1,
            "num_atoms": 6,
        }
    ]
    deduped = ranker.rank_candidates(meta_dup, [_success_result(m["name"], m["p_wall"]) for m in meta_dup])
    assert len(deduped) == 2 and next(c for c in deduped if c.smiles == "c1ccccc1").name == "cand_A_conf4"

    ranker_ratio = FunnelRanker(target_spec={"min_wall_pressure_bar": 3.0, "max_solvation_kcal": -2.0})
    ranked_ratio = ranker_ratio.rank_candidates(
        [
            {
                "name": "cand_high_ratio",
                "smiles": "CC",
                "rl_reward": 1.0,
                "p_wall": 15000.0,
                "contact_ratio": 4.5,
                "omega_solv": -2.5,
                "mw": 30.0,
                "num_atoms": 2,
            },
            {
                "name": "cand_low_ratio",
                "smiles": "CO",
                "rl_reward": 1.0,
                "p_wall": 5000.0,
                "contact_ratio": 1.5,
                "omega_solv": -2.5,
                "mw": 32.0,
                "num_atoms": 2,
            },
        ],
        [
            _success_result("cand_high_ratio", 15000.0, contact_ratio=4.5),
            _success_result("cand_low_ratio", 5000.0, contact_ratio=1.5),
        ],
    )
    assert ranked_ratio[0].name == "cand_high_ratio" and ranked_ratio[0].funnel_score > ranked_ratio[1].funnel_score
