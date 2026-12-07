# Changelog

All notable changes to **cfd-torch-labs** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- MIT `LICENSE`, `CITATION.cff`, and `CHANGELOG.md` for open-source academic reuse.
- Publication-grade showcase figures under `docs/assets/figures/` and redesigned flagship `README.md` with above-the-fold visual results and 2-command quickstart.
- Interactive bilingual (EN / PT-BR) GitHub Pages landing portal at `docs/index.html`.

## [0.1.0] - 2026-12-06

### Added
- **Extensible Multi-Method Core:** `MODEL_REGISTRY` and `METHOD_REGISTRY` (`src/core/registry.py`), unified CLI (`run.py`), typed YAML configuration schemas, deterministic RNG seeding, and full experiment provenance (`config.yaml`, `metadata.json`, `metrics.json`, `history.csv`).
- **Track 1 — 2D Laminar Navier-Stokes PINNs:**
  - `primitive` $(u, v, p)$ and exact divergence-free `streamfunction` $(\psi, p)$ formulations (`src/physics/navier_stokes.py`).
  - `CFDNet` supporting standard MLP, Wang et al. (2021) Modified MLP, domain normalization, Xavier initialization, and optional Fourier features (`src/models/pinn.py`).
  - Low-discrepancy Sobol/LHS sampling, independent boundary sampling with corner-singularity margin, and two-stage `Adam + CosineAnnealingLR` → `L-BFGS (strong_wolfe)` optimization.
  - Analytical Kovasznay (1948) verification ($< 10^{-11}$ residual in `float64`), quantitative Ghia, Ghia & Shin (1982) validation (`1.07%` $u$ rel. $L_2$ at $Re = 100$), 2×2 CFD diagnostic dashboards, and ParaView `.vtk` export.
- **Track 2 — 3D RANS Turbulence Modeling & TBNN Evolution (Ling 2016 → Modern):**
  - 3D kinematics (`grad_u[..., i, j] = dU_i/dx_j`, OpenFOAM transpose helper, `ling2016` and `wu2018` scaling).
  - Pope (1975) 5 scalar invariants & 10 $SO(3)$-equivariant basis tensors and Wu, Xiao & Paterson (2018) 47 minimal integrity basis invariants ($\{S, R, A_p, A_k\}$), verified to $< 10^{-11}$ in `float64`.
  - Lumley/Banerjee realizability eigenvalues, barycentric triangle coordinates, isotropic projection, and differentiable realizability penalty loss.
  - Registered model hierarchy: `BoussinesqBaseline`, `LingTBNN` (2016), `ResidualTBNN`, `HeteroscedasticTBNN`, and `DeepEnsembleTBNN` ($\beta$-NLL epistemic + aleatoric UQ).
  - PyTorch-native *a posteriori* 2D square-duct secondary-flow RANS solver (exact spectral DST-I Poisson solver) reproducing Prandtl's 8 corner vortices (`2.01%` TBNN vs `96.11%` Boussinesq rel. $L_2$).
- **Cross-Platform Data & OpenFOAM Integration (Windows / Linux / macOS):**
  - Cross-platform Kaggle dataset downloader (`scripts/download_kaggle_dataset.py`) and McConkey et al. (2021) `.npy`/`.csv` → `.npz` ingestion CLI (`scripts/prepare_mcconkey_duct.py`).
  - OpenFOAM ASCII field reader/writer (`src/io/openfoam.py`) and TorchScript (`tbnn_openfoam.pt`) + portable JSON ABI v1.0 (`tbnn_weights.json`) exporter (`scripts/export_tbnn_openfoam.py`).
  - Apple Silicon (`mps`), CUDA, and CPU device parity + 57 automated `pytest` tests and lightweight CPU GitHub Actions CI.
