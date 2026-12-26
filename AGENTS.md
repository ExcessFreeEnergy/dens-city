# AGENTS.md: Developer & Agent Reference Guide for `dens-city`

`dens-city` is a statistical mechanics Classical Density Functional Theory (cDFT) and generative molecular platform implemented in `tinygrad` and `PufferLib`.

---

## 1. Codebase Architecture

All source code lives under `src/dens_city/`:
- **`cdft`**: Variational Classical Density Functional Theory engine, planar FMT convolution kernels, ALPB Generalized Born continuum solvation, GPU 3D COSMO-RS (`BatchedCOSMORS`), and variational solvers (`TinyCDFT`, `BatchedTinyCDFT`, `KernelBuilder`, `GeneralizedBornSolvation`).
- **`boltzmann`**: Boltzmann Generator normalizing flows (`Base2CartesianFlow`), Hamiltonians (`MicroscopicEnergy`), geometry relaxation (`BatchedLBFGS`), and quantum surrogate force fields (`EGNNForceField`, predicting only microscopic $q_i(x), U(x), F(x)$ with zero empirical solvation residual heads).
- **`swarm`**: Reinforcement learning molecular swarm environment (`CDFTSwarmEnv`), stack-allocated C99 atomistic AQS deformation/fracture mechanics (`mechanics_eval.h`), PPO trainer with curriculum learning (`SwarmPuffeRLTrainer`), and generative molecular funnels with Stage 3b GPU `EGNNForceField` axial strain verification.
- **`ui`**: High-performance 3D Raylib molecular visualization engine and unified CLI (`main`, `MoleculeViewer`, `cli`).
- **`utils`**: Molecular data loader, Tripos `.mol2` parser, pure-nomenclature PC-SAFT/Wertheim/Kirkwood solvent EOS (`solvents.py`), EOS solvers, benchmark datasets (`FreeSolvDataset`, `SolvatumDataset`), and validation/reporting routines (`verify_pipeline_against_dataset`).
- **`server`**: Model Context Protocol (MCP) server and FastAPI REST endpoints for autonomous agent execution.
- **`wikiskill`**: Persistent knowledge co-evolution engine, raw trace recorder, maintainer, proposer, and empirical gating harness.

---

## 2. Tooling & Environment Directives

> [!IMPORTANT]
> Always use `uv` and the local virtual environment (`.venv`). Never use system `pip` or Conda.
> - **Sync Dependencies**: `uv sync`
> - **Run Test Suite**: `uv run pytest tests/ -v`
> - **Code Quality**: `uv run ruff check src/ tests/` and `uv run ruff format --check src/ tests/`
> - **CLI Execution**: `uv run dens-city [args]`

---

## 3. Persistent Knowledge Base & Anti-Pattern Audit (WikiSkill)

To eliminate the recurring cycle of **fixing, forgetting, and reimplementing errors** (per arXiv:2608.27454v1), all physical invariants, mathematical derivations, and compiler rules are maintained in the **WikiSkill persistent knowledge base**:

- **Active Skill**: [`.agents/skills/cdft-wikiskill/SKILL.md`](file:///home/gauss/code/cdft_sim/dens-city/.agents/skills/cdft-wikiskill/SKILL.md) — 30 core procedural rules for cDFT, 3D COSMO-RS, pure-nomenclature solvent EOS, C99 AQS mechanics, Boltzmann flows, EGNNs, and Tinygrad.
- **Pattern Catalog**: [`.agents/wikiskill/wiki/index.md`](file:///home/gauss/code/cdft_sim/dens-city/.agents/wikiskill/wiki/index.md) — Single-line `[Problem | Cause | Fix]` summaries for all 25 verified patterns in `patterns/`.
- **Anti-Pattern Audit Ledger**: [`.agents/wikiskill/wiki/skill-impact.md`](file:///home/gauss/code/cdft_sim/dens-city/.agents/wikiskill/wiki/skill-impact.md) — Historical audit log of all past proposals and outcomes. **Never repeat previously rejected approaches.**
- **Lifecycle Automation**: Managed automatically via [`.agents/hooks.json`](file:///home/gauss/code/cdft_sim/dens-city/.agents/hooks.json):
  - `PostToolUse`: Automatically captures execution failure traces into `raw/traces/`.
  - `PreInvocation`: Intercepts user queries and proactively surfaces relevant pattern links into context.

### Essential Rules of Engagement:
1. **Zero Hardcoded Parameters**: Derive all physical parameters ($\sigma_i, \epsilon_i, q_i$) dynamically from input `.mol2` files and standard force field tables.
2. **Consult Patterns Before Modifying Solvers**: Check `wiki/index.md` before altering cDFT potentials, normalizing flows, EGNN layers, or Tinygrad JIT kernels.
3. **Audit Against Rejections**: Verify proposed approaches against `skill-impact.md` or via `uv run dens-city --wikiskill-audit <target>`.
4. **High-Throughput GPU Batch Sizing**: Maximize engine throughput by starting EGNN batch sizes at $B = 128$; decrease in powers of 2 ($64 \to 32$) only if dense pair tensors $(B \cdot s, N, N, 1)$ encounter GPU VRAM limits.
5. **Autograd Parameter Gradient Detachment**: Always clear parameter gradients (`for p in nn.state.get_parameters(self): p.grad = None`) after reverse-mode force extraction in inference loops to prevent memory graph leaks.

---

## 4. End-to-End Thermodynamic Validation Directives

`dens-city` provides direct CLI entrypoints for validating predictions against experimental thermodynamic benchmarks:

### 4.1 FreeSolv Aqueous Validation (642 molecules)
```bash
# 1. Full end-to-end simulation from scratch:
uv run dens-city --verify-freesolv --run-e2e

# 2. Fast statistical validation from existing simulation results:
uv run dens-city --verify-freesolv --results-dir runs/batch_sota_ensembled

# 3. Populate FreeSolv test dataset into data/test_data/ (if needed):
uv run dens-city --populate-test-data --all-freesolv
```

### 4.2 Solv@TUM / Solvatum Multi-Solvent Validation (5,952 pairs across 146 solvents)
```bash
# 1. Fast statistical validation from existing simulation results:
uv run dens-city --verify-solvatum

# 2. Fast statistical validation from a specific results directory:
uv run dens-city --verify-solvatum --results-dir runs/batch_solvatum_e2e

# 3. Full end-to-end multi-solvent simulation from scratch:
uv run dens-city --verify-solvatum --run-e2e

# 4. Populate Solvatum test dataset into data/test_data/ (if needed):
uv run dens-city --populate-test-data --all-solvatum

# 5. Train pure quantum-charge & 3D dipole EGNN checkpoint (zero expt_dG_solv labels):
uv run dens-city --train-quantum-charges --charge-epochs 120
```

### 4.3 Honest First-Principles Statistical Baselines (Zero KRR / Zero `solvent_database.json`)
- **FreeSolv ($N=642$)**: `MAE = 1.546 kcal/mol`, `RMSE = 2.039 kcal/mol`, `bias = +0.677 kcal/mol`, `R = 0.8774`, `R² = 0.7187` (zero-parameter 3D COSMO-RS + Kirkwood water; GAFF baseline `1.114 kcal/mol`).
- **Solvatum ($N=5,952$)**: `MAE = 1.589 kcal/mol`, `RMSE = 2.057 kcal/mol`, `bias = +0.034 kcal/mol`, `R = 0.5685`, `R² = 0.1693` (zero-parameter 3D COSMO-RS + pure-nomenclature solvent EOS; beats literature continuum `1.809 kcal/mol`).
- **Strict No-Cheating Policy**: Delta-KRR (`krr.py`), `solvent_database.json`, KRR checkpoints, EGNN solvation residual heads (`vdw_mlp`, `global_mlp`), and QSPR mechanics proxies are permanently purged.
- **Observable Completeness**: Output rows in `pipeline_summary.jsonl` must have non-null `egnn_energy`, `egnn_force_rms`, finite `solvation_free_energy_kcal_mol`, and `null` `krr_*` fields.

---

## 5. Key CLI Commands Quick Reference

```bash
# Knowledge Base & Audit
uv run dens-city --wikiskill-status
uv run dens-city --wikiskill-audit <pattern_name>
uv run dens-city --wikiskill-consolidate

# FreeSolv E2E Validation
uv run dens-city --verify-freesolv --run-e2e
uv run dens-city --verify-freesolv --results-dir runs/batch_sota_ensembled

# Solvatum Multi-Solvent Validation & Pure Quantum-Charge EGNN Training
uv run dens-city --verify-solvatum
uv run dens-city --verify-solvatum --results-dir runs/batch_20261226_164810
uv run dens-city --train-quantum-charges --charge-epochs 120

# Coupled cDFT & Boltzmann Molecular Pipeline
uv run dens-city --materials argon water methane 5cb --batch-size 512

# 3D Interactive Raylib Visualizer
uv run dens-city --interactive --materials argon water

# Generative Funnel & Swarm Training
uv run dens-city --funnel --spec oled --train-steps 25000
uv run dens-city --train-swarm --spec oled --train-steps 5000000

# Automated Verification & Quality
uv run pytest tests/ -v
uv run ruff check src/ tests/
```

---

## 6. First-Principles Compute Estimation & Platform Selection Protocol

> [!IMPORTANT]
> **NO GUESSWORK MANDATE**: Whenever proposing new solvers, estimating simulation runtimes, or designing multiscale physics pipelines:
> 1. **Zero Guesswork / No Arbitrary Runtimes**: Never assume a numerical calculation will take "overnight", "hours", or "minutes" without deriving algorithmic FLOPs and data throughput from first principles.
> 2. **Calculate FLOPs from First Principles**:
>    $$\text{Total FLOPs} = N_{\text{steps}} \times \text{FLOPs/step}$$
>    Quantify exact complexity for tensor operations, sparse matmuls, and message passing.
> 3. **Hardware Roofline Limits**: Compare computational intensity ($\text{FLOPs/byte}$) against GPU capabilities (RTX 4090: 82.6 TFLOPS FP32 compute, 1,008 GB/s bandwidth; CPU: ~1 TFLOPS, 50 GB/s bandwidth).
> 4. **Select Most Performant Platform (Single-Source Principle)**:
>    - **GPU `tinygrad` (`DEV=NV`) / CUDA**: For batched tensor operations, JIT-compiled matrix-free solvers, and neural force fields.
>    - **Compiled C99 (`-O3 -march=native`)**: For sub-microsecond analytical filters and graph preprocessing.
>    - **Never maintain duplicate CPU and GPU implementations of the same physics logic.**
> 5. **Empirical JIT Verification**: Validate compute estimates with a quick prototype or spike (measuring kernel launch time with `DEBUG=2`, verifying static UOp graphs without continuous recompilation).

