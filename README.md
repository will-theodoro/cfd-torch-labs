# CFD Torch Labs

[![CI](https://github.com/will-theodoro/cfd-torch-labs/actions/workflows/ci.yml/badge.svg)](https://github.com/will-theodoro/cfd-torch-labs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](pyproject.toml)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](pyproject.toml)
[![Docs: Interactive KaTeX](https://img.shields.io/badge/Docs-Interactive%20Mindmaps-0ea5e9.svg)](https://will-theodoro.github.io/cfd-torch-labs/)

**Scientific Machine Learning for Computational Fluid Dynamics in PyTorch (CUDA / Apple MPS / CPU), engineered with exact mathematical Verification & Validation.**
Bridges verified 2D Navier–Stokes **PINNs** (Ghia 1982: `1.07%` rel. $L_2$) and the evolution of **$SO(3)$-equivariant TBNN** turbulence closures from Ling et al. (2016) to Wu et al. (2018) 47 invariants, Deep Ensemble UQ, OpenFOAM export, and *a posteriori* secondary-flow RANS validation.

<p align="center">
  <img src="docs/assets/figures/tbnn_aposteriori_secondary_flow.png" alt="Synthetic square-duct secondary-flow verification: Reference vs Boussinesq vs Wu 2018 47-invariant Deep Ensemble TBNN" width="100%">
  <br>
  <em><b>Synthetic square-duct verification benchmark (unseen Re = 2000):</b> Illustrates the end-to-end TBNN + Wu (2018) implicit/explicit secondary-flow solver pipeline on a controlled nonlinear synthetic anisotropy target. Linear Boussinesq produces zero corner vortices (V = W = 0), while the SO(3)-equivariant Wu (2018) 47-invariant Deep Ensemble TBNN reproduces the 8 counter-rotating vortices of the reference constitutive law. For real DNS turbulence benchmarks, use the Kaggle McConkey et al. (2021) pipeline below.</em>
</p>

---

## 2-Command Quickstart

Works identically on **Windows**, **Linux**, and **macOS** using [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group dev
uv run python run.py --method tbnn --config configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_synthetic.yaml
```

> **Want to run a cross-generation benchmark suite, compose Hydra overrides, run the Cavity PINN, or execute tests?**
> ```bash
> uv run python run.py --method tbnn dataset=duct_synthetic features=wu2018_wu47 model=wu2019_optimal_nut training.epochs=60
> uv run python scripts/run_benchmark_suite.py --suite configs/turbulence/suites/leave_re_out_duct_synthetic.yaml
> uv run python run.py --method pinn --config configs/pinn/cavity_re100_primitive.yaml  # Adam + L-BFGS + Ghia (1982) V&V
> uv run pytest -v                                                                     # 80 float64 MMS, SO(3), Wu-2019, Hydra & solver tests
> ```
>
> 📖 **Full step-by-step guide by scenario** (environment setup from scratch, Kaggle McConkey DNS download & prep, PINN Ghia 1982, OpenFOAM/Rust ABI v1.1 export, and extending with new closures): **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)**.

---

## Interactive Documentation & Mindmaps (EN / PT-BR)

Explore the offline KaTeX-rendered **interactive mindmaps** and **step-by-step derivations** published on GitHub Pages:

👉 **[will-theodoro.github.io/cfd-torch-labs](https://will-theodoro.github.io/cfd-torch-labs/)**

- **Fluid Mechanics & RANS:** Navier–Stokes, Reynolds decomposition, wall units, anisotropy, and Prandtl's 2nd-kind secondary flow ([EN](https://will-theodoro.github.io/cfd-torch-labs/en/mindmaps/01-mecanica-dos-fluidos.html) · [PT-BR](https://will-theodoro.github.io/cfd-torch-labs/mindmaps/01-mecanica-dos-fluidos.html))
- **TBNN Architecture & Coupling:** Pope (1975) basis, Ling (2016) invariance, Lumley realizability, barycentric map ([EN](https://will-theodoro.github.io/cfd-torch-labs/en/mindmaps/02-tbnn.html) · [PT-BR](https://will-theodoro.github.io/cfd-torch-labs/mindmaps/02-tbnn.html))
- **Tensor Mathematics:** Index notation, Cayley–Hamilton reduction, $SO(3)$ equivariance ([EN](https://will-theodoro.github.io/cfd-torch-labs/en/mindmaps/03-matematica.html) · [PT-BR](https://will-theodoro.github.io/cfd-torch-labs/mindmaps/03-matematica.html))
- **Conceptual Guide 01:** Complete derivations from continuum mechanics to Reynolds-stress anisotropy ([EN](https://will-theodoro.github.io/cfd-torch-labs/en/conceitos/01-mecanica-dos-fluidos.html) · [PT-BR](https://will-theodoro.github.io/cfd-torch-labs/conceitos/01-mecanica-dos-fluidos.html))
- **Conceptual Guide 02:** TBNN Evolution — Pope (1975) → Wu (2018) 47 invariants, differentiable realizability, Deep Ensemble UQ & *a posteriori* duct RANS ([EN](https://will-theodoro.github.io/cfd-torch-labs/en/conceitos/02-tbnn-evolucao.html) · [PT-BR](https://will-theodoro.github.io/cfd-torch-labs/conceitos/02-tbnn-evolucao.html))

---

## Verified Benchmark Results

All results below were measured on an **NVIDIA RTX 3050 Laptop GPU** and are backed by **80 automated `float64` verification & unit tests** (exact Kovasznay MMS $< 10^{-11}$, exact $SO(3)$ invariance across all 47 Wu invariants $< 10^{-11}$ with verified functional Jacobian rank 11 and 27/20 $O(3)$ reflection parity, Pope-10 pointwise rank 5, exact Boussinesq / Wu-2018 $\nu_t^{\text{eff}}$ scaling, Wu-2019 optimal $\nu_t^*$ exact orthogonality $< 10^{-12}$, conservative $g^{(1)} > 0$ implicit/explicit splitting, Leave-Geometry-Out split guards, Hydra composition/sweeps, and exact spectral DST-I Poisson solver $< 10^{-13}$).

### Track 1 — 2D Laminar Lid-Driven Cavity PINN ($Re = 100$)

Two-stage optimization (**Adam + CosineAnnealingLR → L-BFGS `strong_wolfe`**) with Sobol collocation points, Wang et al. (2021) Modified MLP, and both `primitive` $(u, v, p)$ and exact divergence-free `streamfunction` $(\psi, p)$ formulations.

| Metric | PINN (`configs/pinn/cavity_re100_primitive.yaml`) | Ghia et al. (1982) | Error |
| :--- | :---: | :---: | :---: |
| Centerline $u(0.5, y)$ | — | Table I (17 stations) | **1.07% rel. $L_2$** (MAE `0.0037`) |
| Centerline $v(x, 0.5)$ | — | Table II (17 stations) | **2.96% rel. $L_2$** (MAE `0.0031`) |
| Primary vortex $(x_c, y_c)$ | `(0.6142, 0.7402)` | `(0.6172, 0.7344)` | `0.0065` Euclidean |
| Primary vortex $\psi_{\min}$ | `-0.10030` | `-0.10342` | `3.0%` |
| Interior PDE residual (RMS) | `0.0248` (`median 0.0146`) | `0` | — |

<details>
<summary><b>View Track 1 Visual Validation (Ghia 1982 Centerlines &amp; 2×2 CFD Dashboard)</b></summary>
<p align="center">
  <img src="docs/assets/figures/pinn_ghia1982_validation.png" alt="Ghia et al. 1982 centerline velocity validation" width="96%">
</p>
<p align="center">
  <img src="docs/assets/figures/pinn_cavity_dashboard.png" alt="2x2 CFD diagnostic dashboard: streamlines, pressure, vorticity, PDE residual" width="92%">
</p>
</details>

### Track 2 — 3D RANS Turbulence Closure & TBNN Evolution (Real McConkey 2021 DNS)

#### A) Real Physical DNS Benchmark — McConkey, Yee & Lien (2021) Square Duct (`komegasst` → Pinelli 2010 DNS)

Strict leave-$Re$-out generalization split over the real Kaggle DNS dataset (`ryleymcconkey/ml-turbulence-dataset`, 96×96 wall-stretched cross-section, 9,216 cells per case):
- **Train:** $Re \in \{1100, 1500, 1800, 2600, 3500\}$ (`46,080` cells) · **Val:** $Re = 2900$ (`9,216` cells) · **Unseen Test:** $Re = 2000$ (`9,216` cells)

| Model (Real McConkey DNS, Unseen $Re = 2000$) | Invariants &amp; Physics Regularization | Test Frob. RMSE | Reduction vs. Exact Boussinesq | $b_{22}-b_{33}$ $R^2$ | Post-Proj Unrealizable | UQ 95% Cov. (5-DoF) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Exact Linear Boussinesq** | $b = -C_\mu (k/\varepsilon) S$ ($C_\mu = 0.09$) | `0.6320` | — | `0.000` | `0.00%` | — |
| **`LingTBNN` (2016)** (`ling2016_mcconkey_duct.yaml`) | Pope 5 inv (`ling2016`), 8×30 Tanh | `0.2581` | **59.2%** | `0.6255` | `0.00%` | — |
| **`DeepEnsembleTBNN` (Wu 47 + UQ)** (`wu2018_47inv_ensemble_uq_mcconkey_duct.yaml`) | **Wu 47 inv** (`wu2018`) + M=5 $\beta$-NLL + $\mathcal{L}_{\text{real}}$ | **`0.2097`** | **66.8%** | **`0.6663`** | **`0.00%`** | **`93.5%`** ($r = 0.978$) |

- Shear-anisotropy generalization on unseen $Re = 2000$ DNS (`DeepEnsembleTBNN`): $b_{12}\; R^2 = 0.759$, $b_{13}\; R^2 = 0.718$, $b_{23}\; R^2 = 0.548$, error-uncertainty correlation $r = 0.978$.

#### B) Real Multi-Geometry **Leave-Geometry-Out** Benchmark — Unseen Separated `periodic_hills` (McConkey et al., 2021)

Strict cross-geometry generalization split (`configs/turbulence/suites/leave_geometry_out_mcconkey_hills.yaml`, inverse-geometry-frequency balancing across 4 distinct flow families):
- **Train (`470,220` cells):** `square_duct` + `parametric_bumps` + `converging_diverging_channel` + `curved_backward_facing_step`
- **Val (`264,908` cells):** held-out cases from training families · **100% Unseen Test (`73,755` cells):** all 5 `periodic_hills` steepness cases ($\alpha = 0.5 \dots 1.5$, massive separation &amp; reattachment)

| Model (Generation) | Test Frob. RMSE ↓ | Reduction vs. Boussinesq | $b^{\text{opt}}$ RMSE ↓ ($\nu_t^*$) | $b^{\perp}$ RMSE ↓ | Explicit Ratio | Post-Proj Unrealizable | UQ 95% Cov. (5-DoF) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exact Linear Boussinesq** | `0.2770` | — | — | — | — | `0.00%` | — |
| **Gen 1 — `LingTBNN` (2016, Pope-5)** | `0.2576` | `+7.0%` | `0.1175` | `0.2620` | `0.97` | `0.00%` | — |
| **Gen 2a — `ResidualTBNN` (Wu 2018, 47-inv)** | `0.2231` | `+19.5%` | `0.0807` | `0.2230` | `0.86` | `0.00%` | — |
| **Gen 2b — `Wu2019OptimalNutTBNN` ($\nu_t^*$ + ortho $b^\perp$)** | `0.2208` | `+20.3%` | **`0.0568`** | `0.2132` | `0.84` | `0.00%` | — |
| **Gen 2c — `DeepEnsembleTBNN` (Wu-47 + $\beta$-NLL UQ)** | **`0.1973`** | **`+28.8%`** | `0.0588` | **`0.1923`** | **`0.83`** | `0.00%` | **`83.8%`** ($r = 0.569$) |

- **Scientific takeaway:** On 100% unseen separated `periodic_hills`, `LingTBNN` (2016) drops from `59.2%` (in-family duct) to `+7.0%` while dumping `97%` of stress into the explicit forcing (`b_opt` RMSE `0.1175` — reproducing Wu et al. 2019's RANS ill-conditioning diagnosis). Wu (2018) 47 invariants nearly triple the gain (`+19.5%`), **`Wu2019OptimalNutTBNN`** (same `37.6k` params) cuts optimal eddy-viscosity error $b^{\text{opt}}$ RMSE by another **29.6%** (`0.0807` → `0.0568`) with $\nu_t^{\text{eff}} \ge 0$ and $\langle b^\perp, S \rangle_F = 0$ by construction, and `DeepEnsembleTBNN` reaches `+28.8%` while flagging the cross-geometry OOD shift (`83.8%` vs `93.5%` in-family).

#### C) Zero-Download Synthetic Verification Benchmark &amp; Mathematical Properties

> [!NOTE]
> The built-in synthetic configs under `configs/turbulence/` (`*_synthetic.yaml`) evaluate on a controlled synthetic constitutive law (`generate_synthetic_square_duct_case`) for fast, zero-download pipeline verification (training, realizability, UQ calibration, and Wu 2018 implicit/explicit 2D secondary-flow solver coupling). Because the synthetic target lies in the Pope tensor family, synthetic runs verify constitutive-law recovery rather than physical turbulence modeling; use the McConkey DNS benchmark above for physical generalization claims.

- **Mathematical structure:**
  - The 10 Pope (1975) basis tensors span the 5D space of symmetric trace-free 3×3 tensors (pointwise rank 5); basis coefficients $g^{(n)}$ are regularized via `lambda_coeff_l2`.
  - The 47 Wu (2018) invariants form a minimal **polynomial integrity basis** with 11 functional degrees of freedom and exact $SO(3)$ invariance (27 even / 20 odd under improper reflections $O(3)\setminus SO(3)$ because $A_p, A_k$ are Levi-Civita pseudotensors).
  - The 2D duct secondary-flow solver uses Wu (2018) implicit/explicit coupling ($\nu_{\text{eff}} = \nu + \nu_t^{\text{eff}}$ implicit + only $b^{\perp}$ explicit, with exact $V=W=0$ for linear Boussinesq and two-way iterative closure re-evaluation on uniform grids; for stretched 3D meshes use [`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn)).

<details>
<summary><b>View Track 2 Visual Diagnostics (UQ Calibration &amp; Lumley Barycentric Map)</b></summary>
<p align="center">
  <img src="docs/assets/figures/tbnn_uq_diagnostics.png" alt="TBNN epistemic/total uncertainty and calibration curve" width="98%">
</p>
<p align="center">
  <img src="docs/assets/figures/tbnn_barycentric_map.png" alt="Lumley/Banerjee barycentric anisotropy triangle" width="56%">
</p>
</details>

---

## Real Kaggle Data & OpenFOAM Integration

### 1. Cross-Platform Kaggle CLI & Downloader (McConkey et al., 2021)
Datasets are never committed to Git. Configure Kaggle CLI 2.x (`~/.kaggle/access_token` or `KAGGLE_API_TOKEN`) or legacy `kaggle.json`, then fetch only the required tabular CSVs (~850 MB):

```bash
# Direct Kaggle CLI (recommended):
kaggle datasets download -d ryleymcconkey/ml-turbulence-dataset -f REF.csv -p data/raw/mcconkey --unzip
kaggle datasets download -d ryleymcconkey/ml-turbulence-dataset -f komegasst.csv -p data/raw/mcconkey --unzip
uv run python scripts/data/prepare_mcconkey_duct.py --raw-dir data/raw/mcconkey --output-dir data/processed/square_duct --rans-model komegasst

# Or via the Python wrapper (delegates to kaggle CLI + records manifest.json + prepares .npz):
uv run python scripts/data/download_kaggle_dataset.py --dataset mcconkey-turbulence --prepare-duct

# Train on real McConkey DNS square duct (single generation or full suite):
uv run python run.py --method tbnn --config configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_mcconkey_duct.yaml
uv run python scripts/run_benchmark_suite.py --suite configs/turbulence/suites/leave_re_out_mcconkey_duct.yaml
```

### 2. OpenFOAM ASCII Field I/O, Direct Case Inference & Native Export
This repository provides the **pure-Python cross-platform OpenFOAM bridge** (zero local OpenFOAM compilation required):

```bash
# Run a priori TBNN inference directly on an OpenFOAM ASCII time directory (writes b_tbnn, R_tbnn, nut_tbnn)
uv run python scripts/openfoam/predict_openfoam_case.py --checkpoint outputs/runs/<tbnn_run>/checkpoints/best.pt --time-dir case/1000

# Export trained TBNN to TorchScript (LibTorch / cfd-openfoam-tbnn) and portable JSON ABI v1.1 (cfd-kernels-rs)
uv run python scripts/openfoam/export_tbnn_openfoam.py --checkpoint outputs/runs/<tbnn_run>/checkpoints/best.pt
```

- Native OpenFOAM ASCII reader/writer (`volScalarField`, `volVectorField`, `volTensorField`, `volSymmTensorField`) with explicit `fvc::grad(U)` transpose handling lives in [`src/io/openfoam.py`](src/io/openfoam.py).
- ParaView `.vtk` export is generated automatically on every PINN run.

### 3. Companion Native Ecosystem Repositories
Heavy native toolchains (OpenFOAM `wmake`/C++ and Rust `PyO3`/`maturin`) are intentionally decoupled into dedicated companion repositories sharing the `tbnn_openfoam.pt` and `tbnn_weights.json` (ABI v1.1) contracts:
- **[`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn)** — OpenFOAM-11 C++17 `RASModel` and `tbnnFoam` solvers for coupled 3D *a posteriori* RANS validation (with opt-in `USE_RUST_KERNELS` and `USE_LIBTORCH` backends).
- **[`cfd-kernels-rs`](https://github.com/will-theodoro/cfd-kernels-rs)** — High-performance Rust (`PyO3`/`maturin` + C-ABI v1.1) kernels for fast OpenFOAM field I/O, `float64` tensor algebra, and zero-LibTorch TBNN + UQ inference.

---

## Extensible & Reproducible Architecture

To make every milestone from **Ling et al. (2016) through 2026** independently traceable and reproducible for external researchers, configurations and models are organized **chronologically by turbulence-closure generation** (`gen0` → `gen5`) while sharing a single verified physics core, evaluation harness, and cross-generation suite runner ([`configs/turbulence/README.md`](configs/turbulence/README.md), [`src/README.md`](src/README.md), [`scripts/README.md`](scripts/README.md), [`tests/README.md`](tests/README.md)).

New closures and CFD solvers plug cleanly into [`src/core/registry.py`](src/core/registry.py) via `@MODEL_REGISTRY.register(...)` and `@METHOD_REGISTRY.register(...)`:

```text
cfd-torch-labs/
├── configs/                                  # Hydra + OmegaConf config tree (see configs/README.md & configs/turbulence/README.md)
│   ├── config.yaml / pinn_config.yaml        # Hydra root entry configs for Track 2 (TBNN) and Track 1 (PINN)
│   ├── dataset/ features/ model/ training/   # Reusable Hydra groups (zero split duplication across generations)
│   ├── pinn/                                 # Track 1: Re=100 (primitive & streamfunction) and Re=400 cavity PINNs
│   └── turbulence/                           # Track 2: Chronological Hydra presets (gen0 -> gen5) + suites/
├── src/                                      # See src/README.md
│   ├── core/registry.py                      # MODEL_REGISTRY & METHOD_REGISTRY
│   ├── physics/
│   │   ├── navier_stokes.py                  # 2D NS residuals, vorticity, Kovasznay exact solution
│   │   └── turbulence/                       # kinematics, Pope-5/10, Wu-47, conservative g1>0 split, Lumley realizability
│   ├── models/
│   │   ├── pinn/                             # CFDNet (MLP, Modified MLP, Fourier features)
│   │   └── turbulence/                       # base (Gen 0), ling2016 (Gen 1), wu2018_residual & uq_ensemble (Gen 2)
│   ├── solvers/duct_secondary_rans.py        # PyTorch spectral DST-I a posteriori duct secondary-flow solver
│   ├── pipelines/                            # pinn_config/evaluation, tbnn_config/runner, benchmark_suite
│   ├── io/openfoam.py                        # Cross-platform OpenFOAM ASCII field reader/writer + optional Rust bridge
│   ├── benchmarks/                           # Ghia et al. (1982) & duct anisotropy / 5-DoF UQ calibration metrics
│   ├── data/                                 # pinn_sampler.py & turbulence_dataset.py (synthetic + McConkey .npz)
│   └── utils/                                # Reproducibility (CUDA/MPS float32/CPU float64) & visualizations
├── scripts/                                  # See scripts/README.md
│   ├── data/                                 # download_kaggle_dataset.py, prepare_mcconkey_duct.py
│   ├── openfoam/                             # export_tbnn_openfoam.py, predict_openfoam_case.py
│   ├── run_benchmark_suite.py                # One-command multi-generation reproduction
│   └── benchmark_gpu.py                      # CPU/CUDA throughput benchmark
├── tests/                                    # 80 tests segmented into physics/, models/, solvers/, integration/
├── docs/                                     # Bilingual EN/PT-BR KaTeX mindmaps, conceptual guides & showcase figures
└── run.py                                    # Unified CLI (`--list-methods`, `--method pinn|tbnn`)
```

---

## References

The formulations, tensor bases, benchmarks, and probabilistic architectures implemented in this repository build directly on the following foundational works:

### Fluid Mechanics, Turbulence Theory & Tensor Integrity Bases
- **Kovasznay, L. I. G. (1948).** *Laminar flow behind a two-dimensional grid.* Mathematical Proceedings of the Cambridge Philosophical Society, 44(1), 58–62.
- **Smith, O. K. (1961).** *Eigenvalues of a symmetric 3 × 3 matrix.* Communications of the ACM, 4(4), 168.
- **Spencer, A. J. M. (1971).** *Theory of invariants.* In A. C. Eringen (Ed.), *Continuum Physics*, Vol. I (pp. 239–353). Academic Press.
- **Pope, S. B. (1975).** *A more general effective-viscosity hypothesis.* Journal of Fluid Mechanics, 72(2), 331–340.
- **Lumley, J. L. (1978).** *Computational modeling of turbulent flows.* Advances in Applied Mechanics, 18, 123–176.
- **Pope, S. B. (2000).** *Turbulent Flows.* Cambridge University Press.
- **Banerjee, S., Krahl, R., Durst, F., & Zenger, C. (2007).** *Presentation of anisotropy properties of turbulence, invariants versus eigenvalue approaches.* Journal of Turbulence, 8, N32.

### Data-Driven Turbulence Closures (TBNN) & Uncertainty Quantification
- **Ling, J., Kurzawski, A., & Templeton, J. (2016).** *Reynolds averaged turbulence modelling using deep neural networks with embedded invariance.* Journal of Fluid Mechanics, 807, 155–166.
- **Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017).** *Simple and scalable predictive uncertainty estimation using deep ensembles.* Advances in Neural Information Processing Systems (NeurIPS), 30.
- **Wu, J.-L., Xiao, H., & Paterson, E. G. (2018).** *Physics-informed machine learning approach for augmenting turbulence models: A comprehensive framework.* Physical Review Fluids, 3(7), 074602.
- **Wu, J.-L., Xiao, H., Sun, R., & Wang, Q. (2019).** *Reynolds-averaged Navier-Stokes equations with explicit data-driven Reynolds stress closure can be ill-conditioned.* Journal of Computational Physics, 376, 111–133.
- **Geneva, N., & Zabaras, N. (2019).** *Quantifying model form uncertainty in Reynolds-averaged turbulence models with Bayesian deep neural networks.* Journal of Computational Physics, 383, 125–147.
- **Kaandorp, M. L. A., & Dwight, R. P. (2020).** *Data-driven modelling of the Reynolds stress tensor using random forests with invariance.* Computers & Fluids, 202, 104497.
- **Seitzer, M., Tavakoli, A., Antic, D., & Martius, G. (2022).** *On the pitfalls of heteroscedastic uncertainty estimation with probabilistic neural networks.* International Conference on Learning Representations (ICLR).

### Benchmarks & DNS/RANS Turbulence Datasets
- **Ghia, U., Ghia, K. N., & Shin, C. T. (1982).** *High-Re solutions for incompressible flow using the Navier–Stokes equations and a multigrid method.* Journal of Computational Physics, 48(3), 387–411.
- **Pinelli, A., Uhlmann, M., Sekimoto, A., & Kawahara, G. (2010).** *Reynolds number dependence of mean flow structure in square duct turbulence.* Journal of Fluid Mechanics, 644, 107–122.
- **Pirozzoli, S., Modesti, D., Orlandi, P., & Grasso, F. (2018).** *Turbulence and secondary motions in square duct flow.* Journal of Fluid Mechanics, 840, 631–655.
- **McConkey, R., Yee, E., & Lien, F.-S. (2021).** *A curated dataset for data-driven turbulence modelling.* Scientific Data, 8, 255.

### Physics-Informed Neural Networks (PINNs)
- **Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).** *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics, 378, 686–707.
- **Tancik, M., Srinivasan, P. P., Mildenhall, B., Fridovich-Keil, S., Raghavan, N., Singhal, U., Ramamoorthi, R., Barron, J. T., & Ng, R. (2020).** *Fourier features let networks learn high frequency functions in low dimensional domains.* Advances in Neural Information Processing Systems (NeurIPS), 33.
- **Wang, S., Teng, Y., & Perdikaris, P. (2021).** *Understanding and mitigating gradient flow pathologies in physics-informed neural networks.* SIAM Journal on Scientific Computing, 43(5), A3055–A3081.

### Configuration & Reproducibility Frameworks
- **Yadan, O. (2019).** *Hydra - A framework for elegantly configuring complex applications.* GitHub. [github.com/hydra-ecosystem/hydra](https://github.com/hydra-ecosystem/hydra)

---

## Datasets & Attribution

Every external dataset used in benchmarks is documented here with full license attribution and never redistributed inside this repository.

### McConkey et al. (2021) — *A curated dataset for data-driven turbulence modelling*
Created by **Ryley McConkey, Eugene Yee, and Fue-Sang Lien** (University of Waterloo):

- **Source (Kaggle):** [ryleymcconkey/ml-turbulence-dataset](https://www.kaggle.com/datasets/ryleymcconkey/ml-turbulence-dataset) (DOI: `10.34740/kaggle/dsv/2637500`)
- **Original Paper:** McConkey, R., Yee, E., & Lien, F.-S. (2021). *A curated dataset for data-driven turbulence modelling*. Scientific Data, 8(1), 255. DOI: [10.1038/s41597-021-01034-2](https://doi.org/10.1038/s41597-021-01034-2)
- **Data License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Modifications:** The original data are **not redistributed** in this repository. Users fetch the raw CSVs directly from Kaggle; local scripts (`scripts/data/prepare_mcconkey_duct.py`) filter flow cases, convert fields into Pope/Ling tensor conventions, compute nondimensional invariants, and pack arrays into local git-ignored `.npz` tensors for PyTorch training.

> **Licensing Note:** The MIT license of this repository applies exclusively to its source code. Each external dataset remains governed by its original license (e.g., CC BY 4.0 for McConkey et al., 2021).

```bibtex
@article{mcconkey2021curated,
  title={A curated dataset for data-driven turbulence modelling},
  author={McConkey, Ryley and Yee, Eugene and Lien, Fue-Sang},
  journal={Scientific Data},
  volume={8},
  number={1},
  pages={255},
  year={2021},
  publisher={Nature Publishing Group},
  doi={10.1038/s41597-021-01034-2}
}

@Misc{Yadan2019Hydra,
  author =       {Omry Yadan},
  title =        {Hydra - A framework for elegantly configuring complex applications},
  howpublished = {Github},
  year =         {2019},
  url =          {https://github.com/hydra-ecosystem/hydra}
}
```

---

## Citation & License

If you use **cfd-torch-labs** in academic work, benchmarks, or teaching, use GitHub's **"Cite this repository"** button ([`CITATION.cff`](CITATION.cff)) or:

```bibtex
@software{teodoro_silva_2026_cfd_torch_labs,
  author  = {Teodoro Silva, Wiliam},
  title   = {{CFD Torch Labs: Scientific Machine Learning for Navier-Stokes PINNs and Equivariant TBNN Turbulence Closures}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/will-theodoro/cfd-torch-labs},
  license = {MIT}
}
```

Released under the [MIT License](LICENSE). See [CHANGELOG.md](CHANGELOG.md) for release history.
