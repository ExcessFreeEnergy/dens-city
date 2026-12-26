"""C-native swarm environment, dynamic fragment engine, RL policy, trainer, and sampler tests."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from dens_city.swarm import compute_batch_diversity, evaluate_molecule_chemistry, run_spec_rl_stage
from dens_city.swarm.env import (
    TOTAL_ACTION_MASK_SIZE,
    TOTAL_OBS_SIZE,
    CDFTSwarmEnv,
    VectorizedSwarmEnv,
    assign_sybyl_types_and_gasteiger,
    ensure_shared_library,
)
from dens_city.swarm.policy import MolecularActionDecoder, MolecularPortEncoder, MolecularSwarmPolicy
from dens_city.swarm.sampler import SwarmCandidateSampler
from dens_city.swarm.spec_loader import (
    PORT_ALKOXYSILANE,
    PORT_AMINE,
    PORT_ANHYDRIDE,
    PORT_CARBOXYL,
    PORT_EPOXIDE,
    PORT_HYDROXYL,
    PORT_ISOCYANATE,
    PORT_SILANOL,
    PORT_THIOL,
    PORT_VINYL,
    SwarmSpecLoader,
    check_port_chemical_compatibility_py,
)
from dens_city.swarm.sweep import CurriculumSweepRunner
from dens_city.swarm.trainer import SwarmCurriculumManager, SwarmPuffeRLTrainer

SPECS_DIR = Path(__file__).resolve().parent / "data"
OLED_SPEC = SPECS_DIR / "conjugated_oled_semiconductors.yaml"
SPONGE_SPEC = SPECS_DIR / "ultra_lightweight_aliphatic_sponges.yaml"
RESIN_SPEC = SPECS_DIR / "sacrificial_h_bond_toughness_resins.yaml"


def _compute_rdkit_pmi(mol: Chem.Mol) -> tuple[float, float, float]:
    conf = mol.GetConformer(0)
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    masses = np.array([a.GetMass() for a in mol.GetAtoms()])
    r = coords - np.average(coords, axis=0, weights=masses)
    inertia = (
        masses[:, None, None] * (np.sum(r**2, axis=1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])
    ).sum(axis=0)
    eigvals = np.sort(np.linalg.eigvalsh(inertia))
    return float(eigvals[0]), float(eigvals[1]), float(eigvals[2])


def test_se3_pmi_parity_cdft_solver_and_env_lifecycle() -> None:
    """SE(3) assembly matches relaxed UFF PMI within 15%, C-cDFT produces bounded observables, and step/mask/.mol2 work."""
    env = CDFTSwarmEnv(seed=99)
    obs, _ = env.reset()
    assert obs.shape == (TOTAL_OBS_SIZE,)
    init_atoms = env.num_atoms
    env.step((0, 3))  # Para-phenylene linker
    assert env.num_atoms > init_atoms

    c_mol = env.get_current_rdkit_mol()
    i1_c, _, i3_c = _compute_rdkit_pmi(c_mol)
    lin_c = (i3_c - i1_c) / i3_c if i3_c > 0 else 0.0
    rd_mol = Chem.Mol(c_mol)
    AllChem.UFFOptimizeMolecule(rd_mol, maxIters=300)
    i1_rd, _, i3_rd = _compute_rdkit_pmi(rd_mol)
    lin_rd = (i3_rd - i1_rd) / i3_rd if i3_rd > 0 else 0.0
    assert abs(lin_c - lin_rd) / max(0.1, lin_rd) < 0.15

    # cDFT pressure/solvation + masking + mechanics heuristics
    env2 = CDFTSwarmEnv(seed=42)
    _, info2 = env2.reset()
    mask = info2["action_mask"]
    n_ports = env2.num_ports
    assert all(mask[p] == 1 for p in range(n_ports)) and all(mask[p] == 0 for p in range(n_ports, 32))
    env2.step((0, 7))  # Amine cap
    assert env2.get_action_mask()[0] == 0 and env2.hbd_count > 0 and env2.hba_count > 0
    if env2.num_ports > 1:
        env2.step((1, 4))  # Ethylene linker
        assert env2.rotatable_fraction > 0.0
    _, _, _, _, fin = env2.step((0, 12))
    assert fin["p_wall_bar"] > 0.0 and abs(fin["omega_solv_kcal"]) < 100.0
    mol2_str = env2.export_mol2_string("test_candidate")
    assert all(tok in mol2_str for tok in ("@<TRIPOS>MOLECULE", "@<TRIPOS>ATOM", "@<TRIPOS>BOND"))


def test_exploit_guards_weight_ceilings_and_vec_env_lifecycle() -> None:
    """Overweight, unreactive-blob, intermediate-reward=0 guards, weight-budget masking, and VectorizedSwarmEnv close guards hold."""
    # Overweight penalty
    env_heavy = CDFTSwarmEnv(
        target_spec={
            "max_solvation_kcal": -3.0,
            "min_wall_pressure_bar": 15.0,
            "max_molecular_weight": 120.0,
            "min_valency": 1,
        },
        seed=99,
    )
    env_heavy.reset()
    env_heavy.step((0, 3))
    env_heavy.step((1, 3))
    _, rew_heavy, term, _, _ = env_heavy.step((0, 12))
    assert term is True and rew_heavy < 0.0

    # Unreactive blob & finalize masking + zero intermediate reward
    env_blob = CDFTSwarmEnv(target_spec={"min_valency": 2, "max_molecular_weight": 850.0}, seed=99)
    env_blob.reset()
    assert env_blob.get_action_mask()[64] == 0
    _, r0, t0, _, _ = env_blob.step((0, 3))
    assert not t0 and r0 == 0.0
    _, r1, t1, _, _ = env_blob.step((1, 3))
    assert not t1 and r1 == 0.0 and env_blob.get_action_mask()[64] == 1
    env_blob.step((2, 6))
    assert env_blob.get_action_mask()[64] == 0
    _, rew_blob, term_blob, _, _ = env_blob.step((3, 6))
    assert term_blob is True and rew_blob < -5.0

    # Trajectory weight ceilings + valence saturation on benzene scaffold
    env_mw = CDFTSwarmEnv(target_spec={"max_molecular_weight": 100.0, "min_valency": 1}, seed=1)
    while env_mw.num_atoms != 6:
        env_mw.reset()
    frag_mask = env_mw.get_action_mask()[32:44]
    for heavy_idx in (0, 1, 2, 3, 5, 9, 10, 11):
        assert frag_mask[heavy_idx] == 0
    for light_idx in (4, 6, 7, 8):
        assert frag_mask[light_idx] == 1
    env_mw.step((0, 8))
    assert env_mw.get_action_mask()[0] == 0 and env_mw.get_action_mask()[1] == 1

    # VectorizedSwarmEnv closed guards
    frag = {
        "name": "mini_c",
        "atoms": [{"atomic_number": 6, "pos": [0.0, 0.0, 0.0]}],
        "bonds": [],
        "ports": [{"origin_atom": 0, "pos": [1.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]}],
    }
    vec_env = VectorizedSwarmEnv(num_envs=2, seed=7)
    try:
        vec_env.set_targets({"min_wall_pressure_bar": 12.0, "max_molecular_weight": 700.0})
        assert vec_env.clear_fragments() == 0 and vec_env.get_num_registered_fragments() == 0
        assert vec_env.register_fragment(frag, is_scaffold=True, fragment_id="mini_c") >= 0
        assert vec_env.get_num_registered_fragments() == 1
        assert vec_env.clear_fragments() == 0
        obs_v, masks_v = vec_env.reset()
        assert obs_v.shape == (2, TOTAL_OBS_SIZE) and masks_v.shape == (2, TOTAL_ACTION_MASK_SIZE)
        sub = vec_env.envs[0]
    finally:
        vec_env.close()
        vec_env.close()
    with pytest.raises(ValueError, match="closed"):
        vec_env.reset()
    with pytest.raises(ValueError, match="closed"):
        vec_env.step(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="closed"):
        sub.step((0, 0))


def test_typed_ports_heteroatom_isolation_and_aerogel_monomers() -> None:
    """SMIRKS 16-bit port compatibility, Z>6 siloxane/amide fix vs O-O/N-O/Si-Si/Hal-Hal blocks, monomers, and SYBYL mol2."""
    port_types = [
        PORT_SILANOL,
        PORT_ALKOXYSILANE,
        PORT_ISOCYANATE,
        PORT_AMINE,
        PORT_ANHYDRIDE,
        PORT_CARBOXYL,
        PORT_HYDROXYL,
        PORT_EPOXIDE,
        PORT_THIOL,
        PORT_VINYL,
    ]
    assert len(set(port_types)) == len(port_types)
    assert all(pt > 0 and (pt & (pt - 1)) == 0 for pt in port_types)

    for a, b in [
        (PORT_SILANOL, PORT_SILANOL),
        (PORT_SILANOL, PORT_ALKOXYSILANE),
        (PORT_ISOCYANATE, PORT_ISOCYANATE),
        (PORT_ISOCYANATE, PORT_HYDROXYL),
        (PORT_ISOCYANATE, PORT_SILANOL),
        (PORT_ISOCYANATE, PORT_AMINE),
        (PORT_ANHYDRIDE, PORT_AMINE),
        (PORT_ANHYDRIDE, PORT_ISOCYANATE),
        (PORT_CARBOXYL, PORT_AMINE),
        (PORT_CARBOXYL, PORT_ISOCYANATE),
        (PORT_EPOXIDE, PORT_AMINE),
        (PORT_THIOL, PORT_VINYL),
        (PORT_VINYL, PORT_VINYL),
    ]:
        assert check_port_chemical_compatibility_py(a, b) and check_port_chemical_compatibility_py(b, a)
    for a, b in [
        (PORT_SILANOL, PORT_AMINE),
        (PORT_EPOXIDE, PORT_SILANOL),
        (PORT_THIOL, PORT_CARBOXYL),
        (PORT_ANHYDRIDE, PORT_VINYL),
        (PORT_ALKOXYSILANE, PORT_ALKOXYSILANE),
        (PORT_HYDROXYL, PORT_HYDROXYL),
    ]:
        assert not check_port_chemical_compatibility_py(a, b)

    def _atom_frag(name: str, z: int, ptype: int, normal=(1.0, 0.0, 0.0)) -> dict:
        return {
            "name": name,
            "atoms": [
                {
                    "atomic_number": z,
                    "pos": [0.0, 0.0, 0.0],
                    "mass": float(z * 2),
                    "charge": 0.0,
                    "sigma": 3.4,
                    "epsilon_k": 100.0,
                    "is_aromatic": False,
                    "ring_id": 0,
                }
            ],
            "bonds": [],
            "ports": [{"origin_atom": 0, "pos": [0.0, 0.0, 0.0], "normal": list(normal), "port_type": ptype}],
        }

    def _allowed(scaf: dict, attach: dict) -> bool:
        e = CDFTSwarmEnv(seed=42)
        e.clear_fragments()
        e.register_fragment(scaf, is_scaffold=True)
        e.register_fragment(attach, is_linker=True)
        e.reset()
        return bool(e.get_action_mask()[33] == 1)

    frag_si = _atom_frag("Si", 14, PORT_SILANOL)
    frag_o = _atom_frag("O", 8, PORT_SILANOL, (-1.0, 0.0, 0.0))
    assert _allowed(frag_si, frag_o) and _allowed(frag_o, frag_si)
    carbonyl = {
        "name": "C=O",
        "atoms": [
            {
                "atomic_number": 6,
                "pos": [0.0, 0.0, 0.0],
                "mass": 12.0,
                "charge": 0.3,
                "sigma": 3.4,
                "epsilon_k": 100.0,
                "is_aromatic": False,
                "ring_id": 0,
            },
            {
                "atomic_number": 8,
                "pos": [0.0, 1.22, 0.0],
                "mass": 16.0,
                "charge": -0.3,
                "sigma": 3.1,
                "epsilon_k": 100.0,
                "is_aromatic": False,
                "ring_id": 0,
            },
        ],
        "bonds": [{"atom_u": 0, "atom_v": 1, "bond_order": 2, "is_rotatable": False}],
        "ports": [{"origin_atom": 0, "pos": [0.0, 0.0, 0.0], "normal": [1.0, 0.0, 0.0], "port_type": PORT_ANHYDRIDE}],
    }
    assert _allowed(carbonyl, _atom_frag("N", 7, PORT_AMINE, (-1.0, 0.0, 0.0)))
    assert not _allowed(frag_o, frag_o) and not _allowed(frag_si, frag_si)
    assert not _allowed(_atom_frag("N_iso", 7, PORT_ISOCYANATE), _atom_frag("O_oh", 8, PORT_HYDROXYL, (-1.0, 0.0, 0.0)))
    for h1 in (9, 17, 35, 53):
        for h2 in (9, 17, 35, 53):
            assert not _allowed(
                _atom_frag(f"H{h1}", h1, PORT_VINYL), _atom_frag(f"H{h2}", h2, PORT_VINYL, (-1.0, 0.0, 0.0))
            )

    # Monomers, dynamic spec registration, and SYBYL/Gasteiger export
    loader = SwarmSpecLoader()
    frag_n3300a = loader.generate_canonical_3d_fragment(
        "O=C=NCCCCCCn1c(=O)n(CCCCCCN=C=O)c(=O)n(CCCCCCN=C=O)c1=O", name="Desmodur_N3300A"
    )
    frag_btesh = loader.generate_canonical_3d_fragment(
        "[*:1]O[Si](O[*:2])(O[*:3])CCCCCC[Si](O[*:4])(O[*:5])O[*:6]", name="BTESH"
    )
    frag_pmda = loader.generate_canonical_3d_fragment("O=C1N([*:1])C(=O)c2cc3c(=O)n([*:2])c(=O)c3cc12", name="PMDA")
    frag_pir = loader.generate_canonical_3d_fragment("O=c1n([*:1])c(=O)n([*:2])c(=O)n1[*:3]", name="PIR")
    frag_q4 = loader.generate_canonical_3d_fragment("[Si](O[*:1])(O[*:2])(O[*:3])O[*:4]", name="Q4")
    assert 36 <= frag_n3300a["num_atoms"] <= 96 and len(frag_btesh["ports"]) == 6
    assert len(frag_pmda["ports"]) == 2 and len(frag_pir["ports"]) == 3 and len(frag_q4["ports"]) == 4

    env = CDFTSwarmEnv(seed=123)
    env.clear_fragments()
    env.register_fragment(frag_pmda, is_scaffold=True, port_type=PORT_ANHYDRIDE)
    env.register_fragment(frag_btesh, is_linker=True, port_type=PORT_ALKOXYSILANE)
    assert env.get_num_registered_fragments() == 2

    mol = Chem.MolFromSmiles("O=C(N)c1ccc([Si](C)(C)O)cc1")
    types, charges = assign_sybyl_types_and_gasteiger(mol)
    assert all(types[i] == "Si" for i, a in enumerate(mol.GetAtoms()) if a.GetAtomicNum() == 14)
    assert all(types[i] == "O.2" for i, a in enumerate(mol.GetAtoms()) if a.GetAtomicNum() == 8 and a.GetDegree() == 1)
    assert all(types[i] == "N.am" for i, a in enumerate(mol.GetAtoms()) if a.GetAtomicNum() == 7)
    assert any(abs(c) > 1e-4 for c in charges)

    # Zero heap allocations inside C step loop (no brittle wall-clock throughput gate)
    cdll = ctypes.CDLL(str(ensure_shared_library()))
    cdll.benchmark_c_step_rate.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    cdll.benchmark_c_step_rate.restype = ctypes.c_int
    cdll.benchmark_c_step_rate_on_env.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    cdll.benchmark_c_step_rate_on_env.restype = ctypes.c_int
    el, allocs = ctypes.c_double(0.0), ctypes.c_size_t(0)
    assert cdll.benchmark_c_step_rate(2000, ctypes.byref(el), ctypes.byref(allocs)) == 0 and allocs.value == 0
    assert el.value > 0.0
    env_dyn = CDFTSwarmEnv(spec_yaml_path=OLED_SPEC, seed=42)
    el2, allocs2 = ctypes.c_double(0.0), ctypes.c_size_t(0)
    assert (
        cdll.benchmark_c_step_rate_on_env(env_dyn._env_ptr, 2000, ctypes.byref(el2), ctypes.byref(allocs2)) == 0
        and allocs2.value == 0
    )


def test_policy_encoder_decoder_and_masked_sampling() -> None:
    """MolecularPortEncoder, MolecularActionDecoder, and MolecularSwarmPolicy handle 152/65 shapes and never sample masked actions."""
    assert TOTAL_OBS_SIZE == 152 and TOTAL_ACTION_MASK_SIZE == 65
    encoder = MolecularPortEncoder(obs_size=TOTAL_OBS_SIZE, hidden_size=128)
    obs = torch.randn(8, TOTAL_OBS_SIZE)
    for p in range(32):
        obs[:, 24 + 4 * p + 3] = 1.0 if p < 4 else 0.0
    latent, port_embs = encoder(obs)
    assert latent.shape == (8, 128) and port_embs.shape == (8, 32, 128) and torch.isfinite(latent).all()

    decoder = MolecularActionDecoder(hidden_size=128, num_ports=32, num_frags=33)
    mask_dec = torch.zeros(4, TOTAL_ACTION_MASK_SIZE)
    mask_dec[:, 0] = 1.0
    mask_dec[:, 32 + 3] = 1.0
    (port_logits, frag_logits), values = decoder(torch.randn(4, 128), action_mask=mask_dec)
    assert port_logits.shape == (4, 32) and frag_logits.shape == (4, 33) and values.shape == (4, 1)
    assert (port_logits[:, 0] > -1e3).all() and (port_logits[:, 1:] <= -1e3).all()
    assert (
        (frag_logits[:, 3] > -1e3).all() and (frag_logits[:, :3] <= -1e3).all() and (frag_logits[:, 4:] <= -1e3).all()
    )

    policy = MolecularSwarmPolicy(obs_size=TOTAL_OBS_SIZE, hidden_size=128, recurrent=False)
    mask_pol = torch.zeros(10, TOTAL_ACTION_MASK_SIZE)
    mask_pol[:, 2] = 1.0
    mask_pol[:, 32 + 1] = 1.0
    mask_pol[:, 32 + 5] = 1.0
    for _ in range(25):
        out = policy.get_action_and_value(torch.randn(10, TOTAL_OBS_SIZE), action_mask=mask_pol)
        assert (out["action"][:, 0] == 2).all()
        assert ((out["action"][:, 1] == 1) | (out["action"][:, 1] == 5)).all()
        assert (
            torch.isfinite(out["logprob"]).all()
            and torch.isfinite(out["entropy"]).all()
            and torch.isfinite(out["value"]).all()
        )


def test_curriculum_broadcast_and_monotonic_stage_lock() -> None:
    """SwarmCurriculumManager broadcasts C targets (Stage 1 -> 3) and locks stages monotonically."""
    final_targets = SwarmSpecLoader.derive_target_spec(SwarmSpecLoader.load_yaml(OLED_SPEC))
    vec_env = VectorizedSwarmEnv(num_envs=2, spec_yaml_path=OLED_SPEC, seed=42)
    curriculum = SwarmCurriculumManager(final_targets, enabled=True, stage1_max_steps=25000, stage2_max_steps=65000)
    try:
        _, s1 = curriculum.broadcast_to_vec_env(vec_env, progress=0.0)
        obs1, _ = vec_env.reset()
        assert s1 == 1 and np.isclose(obs1[0, -2].item(), 1.0, atol=1e-2)

        _, s3 = curriculum.broadcast_to_vec_env(vec_env, progress=1.0)
        obs3, _ = vec_env.reset()
        assert s3 == 3 and np.isclose(obs3[0, -2].item(), 0.85, atol=1e-2)
    finally:
        vec_env.close()

    cm = SwarmCurriculumManager(final_targets, enabled=True, stage1_max_steps=25000, stage2_max_steps=65000)
    assert cm.compute_targets_for_progress(progress=0.0, global_step=0, valid_rate=0.1)[1] == 1
    assert cm.compute_targets_for_progress(progress=0.01, global_step=5000, valid_rate=0.96)[1] == 3
    t_dip, s_dip = cm.compute_targets_for_progress(progress=0.02, global_step=6000, valid_rate=0.60)
    assert (
        s_dip == 3 and cm.current_stage == 3 and t_dip["max_molecular_weight"] == final_targets["max_molecular_weight"]
    )
    cm2 = SwarmCurriculumManager(final_targets, enabled=True, stage1_max_steps=25000, stage2_max_steps=65000)
    assert cm2.compute_targets_for_progress(progress=0.0014, global_step=70000, valid_rate=None)[1] == 3


def test_pufferl_trainer_epoch_telemetry_sa_and_checkpointing(tmp_path: Path) -> None:
    """SwarmPuffeRLTrainer executes PPO epoch, logs KL/SA/dynamic entropy telemetry, early-stops, and roundtrips checkpoints."""
    target_sponge = SwarmSpecLoader.derive_target_spec(SwarmSpecLoader.load_yaml(SPONGE_SPEC))
    vec_env = VectorizedSwarmEnv(num_envs=4, spec_yaml_path=SPONGE_SPEC, seed=99)
    trainer = SwarmPuffeRLTrainer(
        vec_env=vec_env,
        policy=MolecularSwarmPolicy(obs_size=TOTAL_OBS_SIZE, hidden_size=64, recurrent=False),
        final_target_spec=target_sponge,
        total_timesteps=200,
        horizon=8,
        learning_rate=1e-3,
        minibatch_size=16,
        update_epochs=2,
        use_curriculum=True,
        sa_penalty=True,
        dynamic_entropy_scaling=True,
        early_stopping=True,
        early_stopping_lookback=16,
        early_stopping_delta=0.05,
        checkpoint_dir=tmp_path,
        device="cpu",
    )
    try:
        m = trainer.train_epoch()
        assert m["epoch"] == 1 and m["global_step"] == 32
        for k in (
            "loss/policy",
            "loss/value",
            "env/score",
            "loss/approx_kl",
            "loss/clipfrac",
            "loss/entropy",
            "loss/explained_variance",
            "env/sa_score",
            "env/r_sa_penalty",
        ):
            assert np.isfinite(m[k])
        assert m["loss/entropy"] > 0.0 and m["loss/approx_kl"] >= 0.0 and m["loss/dynamic_ent_scale"] >= 2.0

        trainer.ema_history.clear()
        trainer.reward_ema = 5.50
        trainer.ema_history.append((16, 5.505, {"p_wall": 25.0, "omega_solv": -4.0, "valid_rate": 0.90}))
        trainer.global_step = 64
        assert trainer._check_early_stopping(stage_idx=3, avg_p_wall=25.0, avg_omega=-4.0, valid_rate=0.90) is True
        assert trainer.early_stopped and (tmp_path / "trained_policy.pt").exists()

        reloaded = SwarmPuffeRLTrainer(
            vec_env=vec_env,
            policy=MolecularSwarmPolicy(obs_size=TOTAL_OBS_SIZE, hidden_size=64, recurrent=False),
            final_target_spec=target_sponge,
            device="cpu",
        )
        reloaded.load_checkpoint(tmp_path / "trained_policy.pt")
        assert reloaded.global_step == 64
    finally:
        vec_env.close()


def test_dynamic_sa_thresholds_and_constellation_sweep(tmp_path: Path) -> None:
    """Spec loader derives calibrated SA thresholds per chemistry family and CurriculumSweepRunner exports Constellation JSON."""
    expected = {
        "sacrificial_h_bond_toughness_resins.yaml": (5.5, 1.0),
        "conjugated_oled_semiconductors.yaml": (5.0, 1.5),
        "fluorinated_battery_electrolytes.yaml": (5.2, 1.5),
        "ultra_lightweight_aliphatic_sponges.yaml": (4.5, 2.0),
        "sterically_hindered_drug_inhibitors.yaml": (4.5, 2.0),
    }
    for fname, (thresh, slope) in expected.items():
        derived = SwarmSpecLoader.derive_target_spec(SwarmSpecLoader.load_yaml(SPECS_DIR / fname))
        assert (derived["sa_threshold"], derived["sa_penalty_slope"]) == (thresh, slope)

    runner = CurriculumSweepRunner(spec_yaml_paths=[SPONGE_SPEC], output_dir=tmp_path, seed=123)
    hypers = runner.sample_hyperparameters()
    hypers.update({"horizon": 8, "minibatch_size": 16, "hidden_size": 64})
    rec = runner.run_trial(
        trial_id=1, spec_path=SPONGE_SPEC, hypers=hypers, total_timesteps=64, num_envs=2, device="cpu"
    )
    assert rec["trial_id"] == 1
    data = json.loads((tmp_path / f"trial_0001_{SPONGE_SPEC.stem}.json").read_text(encoding="utf-8"))
    assert "learning_rate" in data["args"]["train"] and "policy" in data["args"] and "vec" in data["args"]
    for req in ("agent_steps", "uptime", "env/score", "env/perf", "loss/policy", "loss/approx_kl"):
        assert isinstance(data["metrics"][req], list) and len(data["metrics"][req]) > 0


def test_swarm_chemistry_diversity_sampler_and_rl_stage(tmp_path: Path) -> None:
    """Chemistry evaluation, Tanimoto diversity, SwarmCandidateSampler rollout, and run_spec_rl_stage summary work end-to-end."""
    benz = evaluate_molecule_chemistry(Chem.MolFromSmiles("c1ccccc1"))
    asp = evaluate_molecule_chemistry(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))
    assert benz["valid"] and benz["smiles"] == "c1ccccc1" and 1.0 <= benz["sa_score"] <= 2.5
    assert asp["valid"] and asp["sa_score"] < 3.0

    mols = [Chem.MolFromSmiles(s) for s in ("c1ccccc1", "c1ccc(cc1)N", "c1ccc2c(c1)cccc2")]
    mean_sim, div, uniq = compute_batch_diversity(mols)
    assert uniq == 3 and 0.0 <= mean_sim <= 1.0 and np.isclose(div, 1.0 - mean_sim)

    policy = MolecularSwarmPolicy(hidden_size=128, recurrent=False)
    sampler = SwarmCandidateSampler(
        policy=policy, spec_path=OLED_SPEC, num_envs=4, device="cpu", target_n_particles=128
    )
    cbatch = sampler.sample_candidates(total_candidates=16, max_rollout_steps=5000, temperature=1.0)
    assert cbatch.num_candidates > 0 and cbatch.coords.shape[1:] == (128, 3) and cbatch.sigmas.shape[1] == 128
    assert len(cbatch.metadata) == cbatch.num_candidates
    mol_batch = cbatch.slice_molecular_batch(start_idx=0, count=8, batch_size=16)
    assert mol_batch.batch_size == 16 and mol_batch.sigmas.shape == (16, 128)

    summary = run_spec_rl_stage(
        spec_path=OLED_SPEC, timesteps=256, num_candidates=10, num_envs=4, horizon=8, device="cpu", output_dir=tmp_path
    )
    assert summary["spec_name"] == "conjugated_oled_semiconductors" and summary["validity_rate_pct"] >= 90.0
    assert summary["sa_score_mean"] < 8.0 and summary["internal_diversity"] > 0.0 and len(summary["candidates"]) == 10
    assert (tmp_path / "conjugated_oled_semiconductors_evaluation.json").exists()


def _eval_smiles_mechanics_c99(smi: str) -> dict[str, float]:
    from dens_city.swarm.env import evaluate_molecule_mechanics_c99

    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mol, params)
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    conf = mol.GetConformer()
    coords = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(mol.GetNumAtoms())
        ],
        dtype=np.float32,
    )
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int32)
    ar = np.array([1 if a.GetIsAromatic() else 0 for a in mol.GetAtoms()], dtype=np.int32)
    bonds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), 4 if b.GetIsAromatic() else int(b.GetBondTypeAsDouble()))
        for b in mol.GetBonds()
    ]
    return evaluate_molecule_mechanics_c99(coords, z, bonds, is_aromatic=ar)


def test_adversarial_mechanics_anti_cheat_and_zero_malloc() -> None:
    """First-principles C99 AQS mechanics defeats all 4 QSPR proxy traps and allocates zero bytes in c_step."""
    # 1. Pendant lateral aromatic rings must NOT increase axial tensile strength sigma_max
    rod = _eval_smiles_mechanics_c99("c1ccc(-c2ccc(-c3ccccc3)cc2)cc1")
    pendant = _eval_smiles_mechanics_c99("c1ccc(-c2cc(-c3ccccc3)c(-c3ccccc3)cc2)cc1")
    assert pendant["tensile_strength_gpa"] < rod["tensile_strength_gpa"]
    assert pendant["youngs_modulus_gpa"] < rod["youngs_modulus_gpa"]

    # 2. Weakest-link central peroxide (-O-O-) / disulfide (-S-S-) lowers sigma_max & E despite rod linearity
    peroxide = _eval_smiles_mechanics_c99("c1ccc(OOc2ccccc2)cc1")
    disulfide = _eval_smiles_mechanics_c99("c1ccc(SSc2ccccc2)cc1")
    assert peroxide["tensile_strength_gpa"] < rod["tensile_strength_gpa"]
    assert disulfide["tensile_strength_gpa"] < rod["tensile_strength_gpa"] * 0.65
    assert disulfide["youngs_modulus_gpa"] < rod["youngs_modulus_gpa"] * 0.40

    # 3. Outward non-bridging -OH gives strictly zero H-bond energy; load-bridging H-bond loop is attractive
    from dens_city.swarm.env import evaluate_molecule_mechanics_c99

    coords_bridge = np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.38, 0.0, 0.0], [4.28, 0.0, 0.0], [5.68, 0.0, 0.0]],
        dtype=np.float32,
    )
    coords_outward = coords_bridge.copy()
    coords_outward[2] = [1.4, 0.98, 0.0]
    zs = np.array([6, 8, 1, 8, 6], dtype=np.int32)
    bs = [(0, 1, 1), (1, 2, 1), (3, 4, 1)]
    hb_bridge = evaluate_molecule_mechanics_c99(coords_bridge, zs, bs)
    hb_outward = evaluate_molecule_mechanics_c99(coords_outward, zs, bs)
    assert hb_bridge["hbond_rupture_energy_ev"] < -0.15
    assert hb_outward["hbond_rupture_energy_ev"] == pytest.approx(0.0, abs=1e-6)

    # 4. Sterically hindered 2,2',6,6'-tetramethylbiphenyl is stiffer axially than unhindered biphenyl & diphenylethane
    biphenyl = _eval_smiles_mechanics_c99("c1ccc(-c2ccccc2)cc1")
    tetra_mb = _eval_smiles_mechanics_c99("Cc1cccc(C)c1-c2c(C)cccc2C")
    dpe = _eval_smiles_mechanics_c99("c1ccc(CCc2ccccc2)cc1")
    assert tetra_mb["youngs_modulus_gpa"] > biphenyl["youngs_modulus_gpa"]
    assert tetra_mb["youngs_modulus_gpa"] > dpe["youngs_modulus_gpa"] * 2.0

    # 5. Zero heap allocations inside C99 c_step rollout loop with AQS mechanics enabled
    lib = ctypes.CDLL(str(ensure_shared_library()))
    lib.benchmark_c_step_rate.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.benchmark_c_step_rate.restype = ctypes.c_int
    elapsed, allocs = ctypes.c_double(0.0), ctypes.c_size_t(0)
    assert lib.benchmark_c_step_rate(500, ctypes.byref(elapsed), ctypes.byref(allocs)) == 0
    assert allocs.value == 0
