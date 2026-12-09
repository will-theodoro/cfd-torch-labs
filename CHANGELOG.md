# Changelog

All notable changes to **cfd-torch-labs** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Phase 1 — Multi-Geometry McConkey Benchmarks & Wu et al. (2019) Optimal Eddy Viscosity ($\nu_t^*$):**
  - Full 6-geometry McConkey et al. (2021) CSV pair (`komegasst.csv` + `REF.csv`) ingestion via `scripts/data/prepare_mcconkey_all.py` covering all **38 real DNS/LES cases** (`square_duct`, `periodic_hills`, `parametric_bumps`, `converging_diverging_channel`, `curved_backward_facing_step`, `flat_plate`) with `wall_dist`, `omega`, `nut_rans`, `k_ref`, and `u_ref` saved in normalized `.npz` files + `mcconkey_manifest.json`.
  - Strict **Leave-Geometry-Out** physical split validation (`split_protocol: "leave_geometry_out"`) and inverse-geometry-frequency balancing (`balance_geometries: true`), plus vectorized GPU/CPU tensor batching in `src/pipelines/tbnn_runner.py`.
  - Exact `compute_optimal_eddy_viscosity` decomposition ($\nu_t^* \ge 0$, $b^{\text{opt-lin}}$, $b^{\perp,*}$), `Wu2019OptimalNutTBNN` (`wu2019_optimal_nut`) dual-head $SO(3)$-equivariant orthogonal-anisotropy architecture, and `evaluate_wu2019_conditioning` diagnostics (`b_opt_lin_rmse`, `b_perp_rmse`, `log_nut_star_rmse`, explicit anisotropy ratio).
  - Verified RTX 3050 CUDA Leave-Geometry-Out benchmark on 100% unseen separated `periodic_hills` (`configs/turbulence/suites/leave_geometry_out_mcconkey_hills.yaml`): `Wu2019OptimalNutTBNN` achieved the best implicit optimal eddy-viscosity alignment ($b^{\text{opt}}$ RMSE `0.0568`, 29.6% better than `ResidualTBNN` and 51.7% better than `LingTBNN`), and `DeepEnsembleTBNN` achieved **28.8% Frobenius RMSE reduction** (`0.2770` → `0.1973`) with **83.8%** 5-DoF 95% UQ coverage on an unseen flow geometry.
  - Expanded test suite to **80 automated `float64` & integration tests** (`tests/physics/test_wu2019_and_multigeometry.py`).
- **Real McConkey et al. (2021) Square-Duct DNS Benchmark:** Kaggle CLI 2.x selective download & official CSV pair (`komegasst.csv` + `REF.csv`) ingestion for all 16 real wall-stretched 96×96 DNS cases (`Re = 1100..3500`), achieving **66.8% Frobenius RMSE reduction** (`0.6320` → `0.2097`), $R^2(b_{22}-b_{33}) = 0.6663$, and **93.5%** 5-DoF 95% UQ coverage on unseen `Re = 2000`.
- **Chronological Generation-Indexed Architecture (Phase 0):** Organized `configs/pinn/`, `configs/turbulence/gen{0..5}_*/`, `configs/turbulence/suites/`, `src/models/{pinn,turbulence}/`, `src/pipelines/`, `scripts/{data,openfoam}/`, and `tests/{physics,models,solvers,integration}/`, with architectural rationale READMEs and a unified provenance-tracked `benchmark_suite.py` runner.
- **Hydra + OmegaConf Config Composition:** Adopted `hydra-core>=1.3.2` with reusable `dataset/`, `features/`, `model/`, and `training/` config groups, arbitrary CLI dotlist overrides, `--print-config`, and `-m/--multirun` Cartesian sweeps.
- **Scenario-by-Scenario Reproducibility Cookbook & Attributions:** Added `docs/REPRODUCIBILITY.md`, official Hydra citation (`Yadan2019Hydra`), and full CC BY 4.0 Kaggle/paper attribution for McConkey et al. (2021).
- **JSON ABI v1.1 & Optional Rust Bridge:** Extended `tbnn_weights.json` export (`u_mean`, `wu2018`, Deep Ensemble UQ metadata) with `< 1e-11` float64 parity against `cfd-kernels-rs` and wired optional Rust acceleration in `src/io/openfoam.py`.
- MIT `LICENSE`, `CITATION.cff`, `CHANGELOG.md`, publication-grade figures under `docs/assets/figures/`, and bilingual (EN / PT-BR) GitHub Pages portal at `docs/index.html`.

### Fixed
- **Mathematical & Numerical Audit Fixes:** Exact `compute_boussinesq_anisotropy` and `effective_eddy_viscosity_from_g1` for `wu2018` vs `ling2016`; conservative `split_implicit_explicit_anisotropy` guaranteeing `nu_t_eff >= 0` and exact `b_imp + b_exp == b_total` even for antidiffusive cells (`g^(1) > 0`); Wu (2018) implicit/explicit 2D DST-I solver without eddy-viscosity double-counting, optional two-way `closure_fn` coupling, and batched convergence checks; non-leaky Adam `best_state` snapshotting; 5-DoF UQ calibration with Bessel-corrected `1/(M-1)` epistemic variance; strict empty-validation `ValueError` guard; expanded suite to **75 automated `float64` & integration tests**.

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
