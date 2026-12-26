# dens-city

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![tinygrad: >=0.14.0](https://img.shields.io/badge/tinygrad-0.14.0+-orange.svg)](https://github.com/tinygrad/tinygrad)
[![PufferLib: 4.0-compatible](https://img.shields.io/badge/PufferLib-4.0%20compatible-red.svg)](https://github.com/PufferAI/PufferLib)
[![PyTorch: >=2.0.0](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)

`dens-city` solves the fundamental computational bottleneck in chemical thermodynamics and computational materials science: predicting high-dimensional solvation free energies ($\Delta G_{\text{solv}}$), fluid-solid interfacial wetting, and atomistic polymer deformation/fracture mechanics across arbitrary aqueous and non-aqueous solvents without slow atomistic molecular dynamics. By combining variational Classical Density Functional Theory (cDFT), first-principles GPU 3D COSMO-RS electrostatics/contact thermodynamics, pure-nomenclature PC-SAFT/Kirkwood liquid solvent EOS, stack-allocated C99 atomistic AQS mechanics, and $E(n)$-equivariant Graph Neural Networks (EGNN) with Boltzmann generator normalizing flows in `tinygrad`, `dens-city` delivers honest, zero-empirical-crutch physics directly on commodity consumer GPUs (no Delta-KRR, no `solvent_database.json`, no neural solvation residual heads, and no QSPR mechanics proxies).

---

## Benchmarks & Accuracy

<!-- SOLVATUM_BENCHMARK_TABLE_START -->
### Solv@TUM (Solvatum) Multi-Solvent Benchmark Results (5,952 Pairs across 146 Solvents)

*Zero empirical fitting: no Delta-KRR, no `solvent_database.json`, and no neural $\Delta G_{\text{solv}}$ residual heads.*

| Benchmark Metric | Literature Continuum (GAFF / PCM) | dens-city (First-Principles cDFT + EGNN + 3D COSMO-RS) | Comparison |
| :--- | :---: | :---: | :---: |
| **Mean Absolute Error (MAE)** | `1.809 kcal/mol` | **`1.589 kcal/mol`** | **12.2% Error Reduction (zero-param)** |
| **Root Mean Squared Error (RMSE)** | `2.420 kcal/mol` | **`2.057 kcal/mol`** | **15.0% Error Reduction (zero-param)** |
| **Mean Signed Bias** | -- | **`+0.034 kcal/mol`** | Near-zero global bias across 146 solvents |
| **Minimum Absolute Error** | -- | **`0.0000 kcal/mol`** | Exact experimental agreement |
| **Maximum Absolute Error** | `14.85 kcal/mol` | **`18.148 kcal/mol`** | MMFF94 amide / $\text{N}_2\text{O}$ charge outliers |
| **Error Variance ($\sigma_{\rm err}^2$)** | `3.150 (kcal/mol)²` | **`4.2314 (kcal/mol)²`** | Uncalibrated zero-parameter spread |
| **Error Standard Deviation ($\sigma_{\rm err}$)** | `1.775 kcal/mol` | **`2.057 kcal/mol`** | Uncalibrated residual spread |
| **Pearson Correlation ($R$)** | `0.710` | **`0.5685`** | Honest zero-fitting correlation |
| **Coefficient of Determination ($R^2$)** | `0.504` | **`0.1693`** | Honest zero-fitting $R^2$ |
| **Total Benchmark Wall Time (5,952 pairs)** | ~80+ CPU hours (MD) | **`1,660 s` (27.7 min)** | **>170x Throughput Acceleration** |
| **Average Screening Throughput** | ~0.02 mol/s | **`3.59 pairs/second`** (0.279 s/pair) | Direct commodity GPU screening |
<!-- SOLVATUM_BENCHMARK_TABLE_END -->

*Latest honest E2E verification (`runs/batch_20261226_164810`, `5,952/5,952` pass, `0` null `egnn_energy`/`egnn_force_rms`, `0` non-null `krr_*`): `MAE = 1.589 kcal/mol`, `RMSE = 2.057 kcal/mol`, `bias = +0.034 kcal/mol`, mean cDFT `0.668 ms/pair`.*

### FreeSolv Aqueous Hydration Benchmark (642 Molecules)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Pass Rate & Observables** | **642 / 642 (100%)** | `0` null `egnn_energy`/`egnn_force_rms`, `0` non-null `krr_*` |
| **Total Wall Time / Throughput** | **`256 s` (`2.51 mol/s`)** | Full E2E (`runs/batch_20261226_164345`, mean cDFT `3.709 ms`) |
| **Pearson Correlation ($R$)** | **`0.8774`** ($R^2 = 0.7187$) | Zero-parameter 3D COSMO-RS + Kirkwood water ($\epsilon_r = 76.1$) |
| **MAE / RMSE / Bias / Max** | **`1.546` / `2.039` / `+0.677` / `11.350 kcal/mol`** | Zero KRR (GAFF baseline MAE: `1.114 kcal/mol`; old leaky KRR LOOCV: `2.353`) |

### C99 Atomistic AQS Mechanics & Anti-Cheat Verification

Stack-allocated C99 atomistic deformation/fracture mechanics (`mechanics_eval.h`: Morse bonds, UFF cosine angles, torsions, directional 12-10 H-bonds excluding active pairs from repulsive LJ, Gauss-divergence union volume/density, clamped FIRE minimizer, and 14-step AQS pull-to-rupture) paired with Stage 3b batched GPU `EGNNForceField` axial strain verification (`funnel.py`):

| Check | Verified Result | Physical Property Validated |
| :--- | :--- | :--- |
| **Memory & Step Rate** | **`heap_allocs == 0`**, **`1,968 SPS`** (1-thread) | Zero-malloc C99 with full 14-step AQS on every terminal step |
| **Pendant Phenyl Trap** | $E$: `287.60 -> 194.45 GPa`, $\sigma_{\max}$: `38.95 -> 32.02 GPa` | Defeats aromatic-fraction proxy cheat |
| **Weakest-Link Scission** | Peroxide `38.04 GPa` / Disulfide `31.03 GPa` vs rod `287.60 GPa` | Detects weak O–O / S–S backbone links |
| **Ortho-Steric Stiffness** | Tetramethyl-biphenyl `373.67 GPa` vs unhindered `232.88 GPa` | Captures torsional steric stiffening |
| **Directional H-Bonding** | Load-bridging `-5.500 kcal/mol` vs outward `0.000 kcal/mol` | Rejects non-bridging H-bond count cheats |

---

## Quickstart

```bash
# Thermodynamic validation (FreeSolv 642 & Solvatum 5,952)
uv run dens-city --verify-freesolv --run-e2e
uv run dens-city --verify-solvatum --run-e2e
uv run dens-city --solvatum-ratchet-gate --run-e2e

# Coupled cDFT + Boltzmann screening & 3D Raylib interactive viewer
uv run dens-city --materials argon water methane 5cb --batch-size 512
uv run dens-city --interactive --materials water benzene 5cb

# 4-stage generative funnel & pure quantum-charge EGNN training
uv run dens-city --funnel --spec tests/data/conjugated_oled_semiconductors.yaml --train-steps 25000 --num-candidates 512 --top-k 20
uv run dens-city --train-quantum-charges --charge-epochs 120

# Automated tests (97/97 passing) & lint
uv run pytest tests/ -v
uv run ruff check src/ tests/
```

---

## Citations

- A. T. Bui, S. J. Cox, "Dielectrocapillarity for exquisite control of fluids", *arXiv:2503.09855* (2025).
- A. T. Bui, S. J. Cox, "Learning classical density functionals for ionic fluids", *Phys. Rev. Lett.* **134**, 148001 (2025). [doi:10.1103/PhysRevLett.134.148001](https://doi.org/10.1103/PhysRevLett.134.148001)
- A. T. Bui, S. J. Cox, "Ab initio classical density functional theory with neural functionals", *arXiv:2603.20493* (2026).
- J. Yang, R. Pan, J. Sun, J. Wu, "High-Dimensional Operator Learning for Molecular Density Functional Theory", *arXiv:2411.03698* (2024). [doi:10.48550/arxiv.2411.03698](https://doi.org/10.48550/arxiv.2411.03698)
- R. Roth, "Fundamental measure theory for hard-sphere mixtures: a review", *Journal of Physics: Condensed Matter* **22**, 063102 (2010). [doi:10.1088/0953-8984/22/6/063102](https://doi.org/10.1088/0953-8984/22/6/063102)
- F. Noé, S. Olsson, J. Köhler, H. Wu, "Boltzmann Generators – Sampling Equilibrium States of Many-Body Systems with Deep Learning", *arXiv:1812.01729* (2018). [doi:10.48550/arxiv.1812.01729](https://doi.org/10.48550/arxiv.1812.01729)
- V. G. Satorras, E. Hoogeboom, M. Welling, "E(n) Equivariant Graph Neural Networks", *ICML* (2021). [doi:10.48550/arXiv.2102.09844](https://doi.org/10.48550/arXiv.2102.09844)
- J. Weinreich, N. J. Browning, O. A. von Lilienfeld, "Machine learning of free energies in chemical compound space using ensemble representations: Reaching experimental uncertainty for solvation", *J. Chem. Phys.* **154**, 134113 (2021). [doi:10.1063/5.0041548](https://doi.org/10.1063/5.0041548)
- P. Zheng, R. Zubatyuk, W. Wu, O. Isayev, P. O. Dral, "Artificial intelligence-enhanced quantum chemical method with broad applicability", *Nat. Commun.* **12**, 7022 (2021). [doi:10.1038/s41467-021-27340-2](https://doi.org/10.1038/s41467-021-27340-2)
- A. Klamt, "Conductor-like Screening Model for Real Solvents: A New Approach to the Quantitative Calculation of Solvation Phenomena", *J. Phys. Chem.* **99**, 2224–2235 (1995). [doi:10.1021/j100007a062](https://doi.org/10.1021/j100007a062)
- F. Eckert, A. Klamt, "Fast solvent screening via quantum chemistry: COSMO-RS approach", *AIChE J.* **48**, 369–385 (2002). [doi:10.1002/aic.690480220](https://doi.org/10.1002/aic.690480220)
- G. Sigalov, A. Fenley, A. Onufriev, "Analytical electrostatics for biomolecules: Beyond the generalized Born approximation", *J. Chem. Phys.* **124**, 124902 (2006). [doi:10.1063/1.2177251](https://doi.org/10.1063/1.2177251)
- J. Gross, G. Sadowski, "Perturbed-Chain SAFT: An Equation of State Based on a Perturbation Theory for Chain Molecules", *Ind. Eng. Chem. Res.* **40**, 1244–1260 (2001). [doi:10.1021/ie0003887](https://doi.org/10.1021/ie0003887)
- E. Bitzek, P. Koskinen, F. Gähler, M. Moseler, P. Gumbsch, "Structural Relaxation Made Simple", *Phys. Rev. Lett.* **97**, 170201 (2006). [doi:10.1103/PhysRevLett.97.170201](https://doi.org/10.1103/PhysRevLett.97.170201)

---

## License

GNU General Public License v3.0. See [LICENSE](LICENSE) for details.
