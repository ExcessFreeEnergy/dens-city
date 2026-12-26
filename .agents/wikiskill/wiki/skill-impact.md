# Skill Impact & Proposal Audit Tracker

Record of all proposed skill/code modifications, evaluation outcomes, and diffs.
**Crucial Rule**: Consult this file before proposing changes. NEVER repeat rejected approaches.

| Timestamp | Proposal ID | Target Skill / File | Score Change | Outcome | Summary |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-08-31 14:20:00 UTC | `prop_000001_bootstrap` | `cdft-wikiskill` | 1.000 -> 1.000 (+0.000) | **Accepted** | Bootstrapped initial WikiSkill persistent knowledge engine and Antigravity skill. |
| 2026-09-10 16:30:00 UTC | `prop_000002_universal_solvent_architecture` | `cdft-wikiskill` | 1.809 -> 0.139 (-1.670 kcal/mol) | **Superseded (Purged)** | Legacy Abraham-gated cooperative pooling + `solvent_database.json` + 397D Delta-KRR. Permanently purged due to empirical crutch / LOOCV leakage (honest FreeSolv KRR LOOCV was 2.353 kcal/mol). **Do not reintroduce KRR, `solvent_database.json`, or neural solvation residual heads.** |
| 2026-12-26 17:15:56 UTC | `prop_000003_first_principles_cosmo_rs_and_aqs_mechanics` | `cdft-wikiskill` | FreeSolv raw 10.396 -> 1.546; Solv@TUM lit 1.809 -> 1.589 kcal/mol | **Accepted** | Purged `krr.py`, `solvent_database.json`, KRR checkpoints, EGNN solvation residual heads (`vdw_mlp`, `global_mlp`), and QSPR mechanics proxies. Replaced with GPU 3D COSMO-RS (`BatchedCOSMORS`), pure-nomenclature PC-SAFT/Kirkwood solvent EOS, pure quantum-charge EGNN (`max_delta_q=0.95`, `q_MAE=0.0605 e`, `dip_RMSE=0.714 D`), and zero-malloc C99 atomistic AQS mechanics + Stage 3b GPU axial strain verification. |
