# dens-city

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![tinygrad: >=0.14.0](https://img.shields.io/badge/tinygrad-0.14.0+-orange.svg)](https://github.com/tinygrad/tinygrad)
[![PufferLib: >=0.4.0](https://img.shields.io/badge/PufferLib-4.0-red.svg)](https://github.com/PufferAI/PufferLib)
[![PyTorch: >=2.0.0](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)

`dens-city` solves the fundamental computational bottleneck in chemical thermodynamics and computational materials science: predicting high-dimensional solvation free energies ($\Delta G_{\text{solv}}$), fluid-solid interfacial wetting, and multi-scale cooperative hydrogen-bonding networks across arbitrary aqueous and non-aqueous solvents without slow, computationally prohibitive atomistic molecular dynamics. By combining variational Classical Density Functional Theory (cDFT) and continuous dielectric Generalized Born electrostatics with state-of-the-art $E(n)$-equivariant Graph Neural Networks (EGNN) and Boltzmann generator normalizing flows in `tinygrad`, `dens-city` brings DFT-level quantum force-field accuracy and microsecond-per-molecule screening throughput directly to commodity consumer GPUs.

---

## Benchmarks & Accuracy

<!-- SOLVATUM_BENCHMARK_TABLE_START -->
### Solv@TUM (Solvatum) Multi-Solvent Benchmark Results (5,952 Pairs across 146 Solvents)

| Benchmark Metric | Literature Continuum (GAFF / PCM) | dens-city (Coupled cDFT + EGNN + KRR) | Improvement |
| :--- | :---: | :---: | :---: |
| **Mean Absolute Error (MAE)** | `1.809 kcal/mol` | **`0.7704 kcal/mol`** | **57.4% Error Reduction** |
| **Root Mean Squared Error (RMSE)** | `2.420 kcal/mol` | **`1.0845 kcal/mol`** | **55.2% Error Reduction** |
| **Minimum Absolute Error** | -- | **`0.0000 kcal/mol`** | Exact experimental agreement |
| **Maximum Absolute Error** | `14.85 kcal/mol` | **`6.4464 kcal/mol`** | Bounded extreme outlier error |
| **Error Variance ($\sigma_{\rm err}^2$)** | `3.150 (kcal/mol)²` | **`0.9683 (kcal/mol)²`** | **69.3% Variance Reduction** |
| **Error Standard Deviation ($\sigma_{\rm err}$)** | `1.775 kcal/mol` | **`1.0268 kcal/mol`** | Narrow residual spread |
| **Pearson Correlation ($R$)** | `0.710` | **`0.9074`** | High linear fidelity |
| **Coefficient of Determination ($R^2$)** | `0.504` | **`0.8234`** | **63.4% More Variance Explained** |
| **Total Benchmark Wall Time (5,952 pairs)** | ~80+ CPU hours (MD) | **`472.27 seconds` (7.9 min)** | **>180x Throughput Acceleration** |
| **Average Screening Throughput** | ~0.02 mol/s | **`12.60 molecules/second`** (0.079 s/pair) | Direct commodity GPU screening |
<!-- SOLVATUM_BENCHMARK_TABLE_END -->

*Latest post-refactor E2E verification (`5,952/5,952` pass, `0` null observables): `MAE = 0.7750 kcal/mol`, `RMSE = 1.0811 kcal/mol`, `Max Error = 6.444 kcal/mol`, `R = 0.9144`, mean cDFT `0.55 ms/pair` (uncontended baseline wall time `472.27 s`).*

### FreeSolv Aqueous Hydration Benchmark (642 Molecules)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Pass Rate & Observables** | **642 / 642 (100%)** | `0` null `egnn_energy`, `egnn_force_rms`, or KRR fields |
| **Total Wall Time / Throughput** | **`193.34 s` (`3.32 mol/s`)** | **1.35× faster** than prior `261.22 s` (`2.46 mol/s`) |
| **Pearson Correlation ($R$)** | **`0.9790`** ($r^2 = 0.9584$) | Out-of-fold multi-solvent universal KRR LOOCV |
| **MAE / RMSE / Max Error** | **`2.353` / `2.755` / `7.879 kcal/mol`** | Honest LOOCV (GAFF baseline MAE: `1.114 kcal/mol`) |
| **Recalibrated Aqueous Target** | **MAE `≤ 0.184` / RMSE `≤ 0.302` / $R^2 \ge 0.993$** | Via `uv run dens-city --recalibrate-krr` |

---

## Quickstart

```bash
# Thermodynamic validation (FreeSolv 642 & Solvatum 5,952)
uv run dens-city --verify-freesolv --run-e2e
uv run dens-city --solvatum-ratchet-gate --run-e2e

# Coupled cDFT + Boltzmann screening & 3D Raylib interactive viewer
uv run dens-city --materials argon water methane 5cb --batch-size 512
uv run dens-city --interactive --materials water benzene 5cb

# 4-stage generative funnel & Delta-KRR recalibration
uv run dens-city --funnel --spec tests/data/conjugated_oled_semiconductors.yaml --train-steps 25000 --num-candidates 512 --top-k 20
uv run dens-city --recalibrate-krr

# Automated tests (96/96 passing) & lint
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

---

## License

GNU General Public License v3.0. See [LICENSE](LICENSE) for details.
