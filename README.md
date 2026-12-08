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
uv run python run.py --method tbnn --config configs/tbnn/wu2018_47inv_ensemble_uq.yaml
```

> **Want to run the Lid-Driven Cavity PINN or mathematical verification suite instead?**
> ```bash
> uv run python run.py --method pinn --config configs/default.yaml   # Adam + L-BFGS + Ghia (1982) V&V
> uv run pytest -v                                                   # 66 float64 MMS, SO(3) & solver tests
> ```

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

All results below were measured on an **NVIDIA RTX 3050 Laptop GPU** and are backed by **66 automated `float64` verification & unit tests** (exact Kovasznay MMS $< 10^{-11}$, exact $SO(3)$ invariance across all 47 Wu invariants $< 10^{-11}$ with verified functional Jacobian rank 11 and 27/20 $O(3)$ reflection parity, Pope-10 pointwise rank 5, exact Boussinesq / Wu-2018 $\nu_t^{\text{eff}}$ scaling, and exact spectral DST-I Poisson solver $< 10^{-13}$).

### Track 1 — 2D Laminar Lid-Driven Cavity PINN ($Re = 100$)

Two-stage optimization (**Adam + CosineAnnealingLR → L-BFGS `strong_wolfe`**) with Sobol collocation points, Wang et al. (2021) Modified MLP, and both `primitive` $(u, v, p)$ and exact divergence-free `streamfunction` $(\psi, p)$ formulations.

| Metric | PINN (`configs/default.yaml`) | Ghia et al. (1982) | Error |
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
| **`LingTBNN` (2016)** (`ling2016_square_duct_npz.yaml`) | Pope 5 inv (`ling2016`), 8×30 Tanh | `0.2581` | **59.2%** | `0.6255` | `0.00%` | — |
| **`DeepEnsembleTBNN` (Wu 47 + UQ)** (`mcconkey_wu2018_uq_npz.yaml`) | **Wu 47 inv** (`wu2018`) + M=5 $\beta$-NLL + $\mathcal{L}_{\text{real}}$ | **`0.2097`** | **66.8%** | **`0.6663`** | **`0.00%`** | **`93.5%`** ($r = 0.978$) |

- Shear-anisotropy generalization on unseen $Re = 2000$ DNS (`DeepEnsembleTBNN`): $b_{12}\; R^2 = 0.759$, $b_{13}\; R^2 = 0.718$, $b_{23}\; R^2 = 0.548$, error-uncertainty correlation $r = 0.978$.

#### B) Zero-Download Synthetic Verification Benchmark &amp; Mathematical Properties

> [!NOTE]
> The built-in synthetic configs (`ling2016_duct_synthetic.yaml`, `residual_tbnn_realizable.yaml`, `wu2018_47inv_ensemble_uq.yaml`) evaluate on a controlled synthetic constitutive law (`generate_synthetic_square_duct_case`) for fast, zero-download pipeline verification (training, realizability, UQ calibration, and Wu 2018 implicit/explicit 2D secondary-flow solver coupling). Because the synthetic target lies in the Pope tensor family, synthetic runs verify constitutive-law recovery rather than physical turbulence modeling; use the McConkey DNS benchmark above for physical generalization claims.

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
uv run python scripts/prepare_mcconkey_duct.py --raw-dir data/raw/mcconkey --output-dir data/processed/square_duct --rans-model komegasst

# Or via the Python wrapper (delegates to kaggle CLI + records manifest.json + prepares .npz):
uv run python scripts/download_kaggle_dataset.py --dataset mcconkey-turbulence --prepare-duct

# Train on real McConkey DNS square duct:
uv run python run.py --method tbnn --config configs/tbnn/mcconkey_wu2018_uq_npz.yaml
```

### 2. OpenFOAM ASCII Field I/O, Direct Case Inference & Native Export
This repository provides the **pure-Python cross-platform OpenFOAM bridge** (zero local OpenFOAM compilation required):

```bash
# Run a priori TBNN inference directly on an OpenFOAM ASCII time directory (writes b_tbnn, R_tbnn, nut_tbnn)
uv run python scripts/predict_openfoam_case.py --checkpoint outputs/runs/<tbnn_run>/checkpoints/best.pt --time-dir case/1000

# Export trained TBNN to TorchScript (LibTorch / cfd-openfoam-tbnn) and portable JSON ABI v1.0 (cfd-kernels-rs)
uv run python scripts/export_tbnn_openfoam.py --checkpoint outputs/runs/<tbnn_run>/checkpoints/best.pt
```

- Native OpenFOAM ASCII reader/writer (`volScalarField`, `volVectorField`, `volTensorField`, `volSymmTensorField`) with explicit `fvc::grad(U)` transpose handling lives in [`src/io/openfoam.py`](src/io/openfoam.py).
- ParaView `.vtk` export is generated automatically on every PINN run.

### 3. Companion Native Ecosystem Repositories
Heavy native toolchains (OpenFOAM `wmake`/C++ and Rust `PyO3`/`maturin`) are intentionally decoupled into dedicated companion repositories sharing the `tbnn_openfoam.pt` and `tbnn_weights.json` (ABI v1.0) contracts:
- **[`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn)** — OpenFOAM C++ `RASModel` and `tbnnFoam` solvers for coupled 3D *a posteriori* RANS validation.
- **[`cfd-kernels-rs`](https://github.com/will-theodoro/cfd-kernels-rs)** — High-performance Rust (`PyO3`/`maturin` + C-ABI) kernels for fast OpenFOAM field I/O, `float64` tensor algebra, and zero-LibTorch TBNN inference.

---

## Extensible Architecture

New turbulence closures and CFD solvers plug cleanly into [`src/core/registry.py`](src/core/registry.py) via `@MODEL_REGISTRY.register(...)` and `@METHOD_REGISTRY.register(...)`:

```text
cfd-torch-labs/
├── configs/
│   ├── default.yaml                          # Track 1: Re=100 Cavity PINN (primitive, Modified MLP)
│   ├── cavity_re100_streamfunction.yaml      # Track 1: Re=100 divergence-free streamfunction PINN
│   ├── cavity_re400.yaml                     # Track 1: Re=400 Cavity PINN with Fourier features
│   └── tbnn/                                 # Track 2: Ling (2016), ResidualTBNN, Wu 47 + UQ, McConkey NPZ
├── src/
│   ├── core/registry.py                      # MODEL_REGISTRY & METHOD_REGISTRY
│   ├── physics/
│   │   ├── navier_stokes.py                  # 2D NS residuals, vorticity, Kovasznay exact solution
│   │   └── turbulence/                       # kinematics, Pope (5 inv / 10 T), Wu (47 inv), Lumley realizability
│   ├── models/                               # CFDNet (PINN), Boussinesq/LingTBNN/ResidualTBNN, UQ Ensembles
│   ├── solvers/duct_secondary_rans.py        # PyTorch spectral DST-I a posteriori duct secondary-flow solver
│   ├── io/openfoam.py                        # Cross-platform OpenFOAM ASCII field reader/writer
│   ├── benchmarks/                           # Ghia et al. (1982) & duct anisotropy / UQ calibration metrics
│   ├── data/                                 # Sobol/LHS PINN samplers & synthetic / McConkey .npz duct loaders
│   └── utils/                                # Reproducibility (CUDA/MPS/CPU), CFD & barycentric visualizations
├── scripts/                                  # download_kaggle_dataset, prepare_mcconkey_duct, predict_openfoam_case, export_tbnn_openfoam, benchmark_gpu
├── tests/                                    # 57 float64 mathematical verification & end-to-end smoke tests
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
