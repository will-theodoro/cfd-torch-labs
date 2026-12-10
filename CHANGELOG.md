# Changelog

All notable changes to **cfd-torch-labs** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Interactive Jupyter & Google Colab Notebook Suite (`notebooks/`):**
  - Added 6 chronologically ordered, self-contained, output-stripped walkthrough notebooks (thin wrappers over `src/` and Hydra `configs/` with `MODE = "quick"` vs `"full"` and Colab bootstrap): `01_pinn_cavity_kovasznay_ghia1982.ipynb`, `02_pope_basis_so3_and_lumley_realizability.ipynb`, `03_ling2016_tbnn_classic_square_duct.ipynb` (dedicated faithful Ling, Kurzawski & Templeton 2016 replication with live `float64` $SO(3)$ rotation check on trained weights & learned $g^{(1\dots 10)}$ analysis), `04_square_duct_dns_aposteriori_and_uq.ipynb`, `05_multigeometry_lgo_and_wu2019_optimal_nut.ipynb`, and `06_openfoam_and_rust_deployment_bridge.ipynb`, indexed in `notebooks/README.md`.
  - Added automated CI verification in `tests/integration/test_notebooks.py` (nbformat v4.5 integrity, stripped-output git hygiene, AST syntax, cross-platform paths across all 6 notebooks + live end-to-end execution of zero-download notebooks `02` and `06`), expanding the test suite to **89 automated tests**.
- **Stretched-Mesh 2D Secondary-Flow RANS Solver, Direct DNS `u_ref`/`k_ref` Validation & 5-DoF Visual Reliability Diagrams:**
  - Implemented `solve_poisson_stretched_2d`, `exact_variable_viscosity_curl_2d` (verified to `2.22e-16` analytically and `< 5e-3` via `float64` MMS), `compute_vorticity_source_stretched`, and spectral-preconditioned `solve_duct_secondary_flow_stretched` in `src/solvers/duct_secondary_rans.py`.
  - Wired `u_ref` and `k_ref` into `TurbulenceCase`, `evaluate_anisotropy_predictions` (`reynolds_stress_rmse_dns_k`), and `evaluate_aposteriori_duct_flow` (`dns_u_ref_validation`), enabling real $96\times 96$ wall-stretched *a posteriori* validation on McConkey/Pinelli `square_duct` `Re = 2000` (DNS `b_ref`+`k_ref` solver matches real DNS `u_ref` to `9.29%` rel-$L_2$ and `r = 0.9986`; bootstrapped `DeepEnsembleTBNN` recovers all 8 corner vortices with `r = 0.8456` and `66.92%` rel-$L_2$ vs `100%` Boussinesq).
  - Added publication-grade 5-DoF visual `plot_uq_reliability_diagram` (`uq_reliability_diagram.png`) and fixed 5-DoF reliability curve + 3D `(x, y, z)` cross-section plotting in `src/utils/tbnn_visualization.py`; expanded suite to **86 automated tests**.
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
- **Independent Audit v2 Hardening (Apple Silicon MPS, Solver Consistency, Bootstrapped UQ & Multi-Seed Ablation):**
  - Added automatic CPU `float64` fallback inside `solve_duct_secondary_flow` when `device.type == "mps"` (fixes `TypeError: Cannot convert a MPS Tensor to float64 dtype` on Apple Silicon while preserving `< 1e-13` spectral DST-I precision).
  - Fixed reference diffusion inconsistency in `evaluate_aposteriori_duct_flow` (splitting `b_ref` via optimal `nu_t*(b_ref)` instead of unclipped `C_mu * k^2 / eps`, which was 9× oversized on the synthetic duct), added side-by-side `tbnn_oneway_speed_rel_l2` vs two-way reporting, and added explicit console warnings whenever any solver finishes with `converged=False`.
  - Enabled independent per-member bootstrap minibatch sampling (`training.ensemble_bootstrap: true`) for `DeepEnsembleTBNN` and added 5-level UQ reliability curves (`50/68/80/90/95%`) + Expected Calibration Error (`calibration_ece`) in `evaluate_uq_calibration`.
  - Added actual $k$-$\omega$ SST `nut_rans` linear baseline (`compute_rans_eddy_viscosity_anisotropy`), faithful Ling et al. (2016) `LeakyReLU` default activation for `LingTBNN`, multi-seed (`mean ± std`) aggregation in `benchmark_suite.py` + controlled 3-seed Leave-Geometry-Out ablation on `periodic_hills` (`DeepEnsembleTBNN` `0.1993 ± 0.0017`, `+28.1% ± 0.6%` vs Boussinesq, `+27.7% ± 0.6%` vs SST `nut_rans`, `68.4%/83.5%` UQ coverage, `ECE = 0.078`), accurate Matai & Durbin (2019) `Re_h` metadata (`13,260..27,850`) for `parametric_bumps`, and McConkey et al. (2024, arXiv:2406.11603) attribution for the 9 flat-plate cases; expanded suite to **84 automated tests**.
- **Mathematical & Numerical Audit Fixes:** Exact `compute_boussinesq_anisotropy` and `effective_eddy_viscosity_from_g1` for `wu2018` vs `ling2016`; conservative `split_implicit_explicit_anisotropy` guaranteeing `nu_t_eff >= 0` and exact `b_imp + b_exp == b_total` even for antidiffusive cells (`g^(1) > 0`); Wu (2018) implicit/explicit 2D DST-I solver without eddy-viscosity double-counting, optional two-way `closure_fn` coupling, and batched convergence checks; non-leaky Adam `best_state` snapshotting; 5-DoF UQ calibration with Bessel-corrected `1/(M-1)` epistemic variance; strict empty-validation `ValueError` guard.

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
  - PyTorch-native *a posteriori* 2D square-duct secondary-flow RANS solver (exact spectral DST-I Poisson solver) for synthetic pipeline verification (*historical v0.1.0 note:* the `2.01%` vs `96.11%` figure came from the legacy pre-Wu-split uncoupled solver; see `[Unreleased]` for the Wu 2018/2019 consistent-$\nu_t^*$ 1-way vs 2-way solver diagnostics).
- **Cross-Platform Data & OpenFOAM Integration (Windows / Linux / macOS):**
  - Cross-platform Kaggle dataset downloader (`scripts/download_kaggle_dataset.py`) and McConkey et al. (2021) `.npy`/`.csv` → `.npz` ingestion CLI (`scripts/prepare_mcconkey_duct.py`).
  - OpenFOAM ASCII field reader/writer (`src/io/openfoam.py`) and TorchScript (`tbnn_openfoam.pt`) + portable JSON ABI v1.0 (`tbnn_weights.json`) exporter (`scripts/export_tbnn_openfoam.py`).
  - Apple Silicon (`mps`), CUDA, and CPU device parity + 57 automated `pytest` tests and lightweight CPU GitHub Actions CI.
