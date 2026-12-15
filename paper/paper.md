---
title: 'cfd-torch-labs: A Reproducible PyTorch Laboratory for Navier-Stokes PINNs and Equivariant TBNN Turbulence Closures'
tags:
  - Python
  - PyTorch
  - computational fluid dynamics
  - turbulence modeling
  - tensor basis neural networks
  - physics-informed neural networks
  - uncertainty quantification
  - OpenFOAM
authors:
  - name: Wiliam Teodoro Silva
    corresponding: true
    affiliation: 1
affiliations:
  - name: Independent Researcher, Brazil
    index: 1
date: 15 December 2026
bibliography: paper.bib
---

# Summary

`cfd-torch-labs` is an open-source PyTorch scientific machine learning (SciML) laboratory for Computational Fluid Dynamics (CFD) that integrates method-agnostic physical verification, uncertainty quantification, and reproducible benchmarking across two complementary research tracks. Track 1 implements 2D steady incompressible Navier–Stokes Physics-Informed Neural Networks (PINNs) with both primitive $(u, v, p)$ and exact divergence-free streamfunction $(\psi, p)$ formulations, verified via the analytical Kovasznay solution [@kovasznay1948] and validated against the lid-driven cavity benchmark of @ghia1982. Track 2 implements an extensible hierarchy of 3D Reynolds-Averaged Navier–Stokes (RANS) Reynolds-stress anisotropy closures ($b_{ij}$) grounded in the @pope1975 ten-tensor integrity basis, spanning historical baselines through differentiable solver-in-the-loop models: `BoussinesqBaseline` (Gen 0), `LingTBNN` [@ling2016] (Gen 1), `ResidualTBNN` [@wu2018], `Wu2019OptimalNutTBNN` [@wu2019], `HeteroscedasticTBNN`, and `DeepEnsembleTBNN` (Gen 2), as well as `ImplicitRansTBNN` (Gen 5) with $O(1)$-VRAM implicit fixed-point differentiation.

The software targets CFD researchers, SciML practitioners, and graduate educators who require numerically verified building blocks, strict anti-leakage evaluation protocols, and a direct deployment bridge from PyTorch training to native OpenFOAM and Rust inference.

# Statement of Need

Data-driven turbulence modeling has expanded rapidly since @ling2016 introduced the Tensor Basis Neural Network (TBNN), yet five recurring methodological and engineering barriers hinder reproducible progress across published research codes:

1. **Irreproducible workflows and underpowered evaluations:** Many reference scripts report single-seed runs without locked environments, hardware telemetry, or multi-seed statistical testing, leaving ablation claims indistinguishable from initialization variance.
2. **Spatial data leakage:** Splitting correlated CFD mesh cells randomly across train and test sets—or standardizing invariants across the full dataset—inflates apparent generalization compared to unseen Reynolds numbers or unseen geometries.
3. **Subtle symmetry and numerical-hygiene defects:** Pointwise closures frequently conflate static $O(3)$ equivariance with time-dependent material objectivity, apply elementwise norm clipping that breaks rotational symmetry, fail to preserve @lumley1978 realizability, or divide near-zero degenerate shear invariants ($\lambda_3 = \lambda_4 = 0$) by small clamped standard deviations, amplifying `float32` roundoff by orders of magnitude.
4. **The *a priori* versus *a posteriori* gap:** Lower *a priori* anisotropy error on frozen RANS inputs does not guarantee stable or accurate mean velocities once coupled into a nonlinear RANS solver, where explicit Reynolds-stress closures can be ill-conditioned [@wu2019].
5. **The PyTorch-to-CFD deployment chasm:** Translating trained PyTorch models into compiled C++ production solvers such as OpenFOAM typically requires brittle ad hoc scripts or heavy LibTorch runtime dependencies.

`cfd-torch-labs` addresses these gaps in a unified, MIT-licensed repository backed by 137 automated verification, physics, solver, telemetry, and documentation-consistency tests across `float64` and `float32`.

# Architecture and Scientific Guarantees

## Modular Registry, Configuration, and Telemetry

All closures and experiment workflows plug into lightweight registries (`MODEL_REGISTRY` and `METHOD_REGISTRY`) exposed through a single CLI (`run.py`) powered by Hydra configuration composition. Seven turbulence closures are currently registered and automatically cross-checked against `docs/REPRODUCIBILITY.md` in continuous integration. Deterministic environment management is provided via `uv` and `uv.lock`, while every training and evaluation run emits a structured `hardware_telemetry.json` report (and optional `pytest --telemetry` profiling) tracking wall-clock time, Python `tracemalloc` allocations, process RSS slope, and CUDA peak/reserved VRAM without mandatory third-party monitoring dependencies or per-batch GPU synchronizations.

## Verified Physics Operators and Differentiable Coupling

`cfd-torch-labs` enforces mathematical invariants as automated test gates rather than informal conventions:

- **Closed-form $3\times 3$ eigensolver and $C^\infty$ hard realizability:** Eigenvalues of symmetric trace-free anisotropy tensors are evaluated via an analytical trigonometric solver [@smith1961; @kopp2008] with spectral Cayley–Hamilton backward differentiation, avoiding batched cuSOLVER workspace overhead. Alongside post-hoc isotropic projection onto the @lumley1978 / @banerjee2007 barycentric triangle (`realizability_mode="project"`), `soft_lumley_realizable_map` (`realizability_mode="hard_spectral"`) provides a $C^\infty$ $O(3)$-equivariant radial contraction achieving `0%` Lumley violations even on extreme tensors ($\|b\|_F \sim 10^3$), verified via Haar-measure random orthogonal sampling [@mezzadri2007] and `float64` `gradcheck` at degenerate 1C, 2C, and 3C states.
- **Degenerate invariant hygiene and historical fidelity:** Near-zero invariant standard deviations (`std <= 1e-6`) are sanitized to `1.0` prior to standardization, preventing non-equivariant roundoff amplification while preserving historical fidelity (*Baseline Exception*) for `BoussinesqBaseline` and `LingTBNN`.
- **5-DoF weighted conformal uncertainty quantification:** To address exchangeability violations under cross-geometry covariate shift, `conformal_uq.py` implements weighted split-conformal prediction [@tibshirani2019] over the five independent components of $\mathrm{Sym}_0(\mathbb{R}^3)$, fitting density-ratio weights strictly on unlabeled standardized invariants to preserve zero test-label leakage.
- **$O(1)$-VRAM implicit fixed-point differentiation:** `DifferentiableDuctRANS` executes the 2D duct secondary-flow vorticity–streamfunction solver under `torch.no_grad()` to fixed-point convergence and resolves the adjoint system $(I - J_{\mathcal{F}}^T)v = \nabla_{u^*}\mathcal{L}$ via damped fixed-point iterations using vector-Jacobian products, verified against `float64` finite differences on $17\times 17$ grids. Every *a posteriori* evaluation explicitly declares its canonical coupling regime (`frozen-RANS`, `semi-coupled`, or `full-coupled-RANS`).

## Open-Science Protocol, Data Governance, and Production Bridge

To separate exploratory engineering from confirmatory inference, the repository pairs executable benchmarks with three versioned governance artifacts enforced by `tests/docs/test_cards_consistency.py`:

- **`docs/PROTOCOL.md` (frozen under Git tag `protocol-v1`):** Explicitly classifies prior local measurements reported in `README.md`—including the lid-driven cavity PINN (`1.07%` centerline $u$ relative $L_2$ against @ghia1982), single-seed square-duct DNS tests against @pinelli2010, and 5-seed leave-geometry-out ablations on `periodic_hills`—as *exploratory / post hoc*. For confirmatory testing, `protocol-v1` freezes 10 strictly disjoint seeds (`[1001..1010]`, exact two-sided paired sign-flip permutation floor $p_{\min} = 2/2^{10} = 0.001953$), Holm–Bonferroni multiplicity control, Two One-Sided Tests (TOST) equivalence bounds ($\Delta_{\text{eq}} = \pm 0.010$) [@lakens2017], and a single deterministic CUDA/precision profile.
- **`docs/DATA_CARD.md`:** Follows @gebru2021 to document the curated DNS/LES dataset of @mcconkey2021 (including SHA-256 checksums, case counts across all 6 flow families, CC BY 4.0 licensing, and physical caveats such as $k_{\text{RANS}} \neq k_{\text{DNS}}$) alongside an explicit warning that the built-in synthetic duct generator serves strictly for software verification rather than physical modeling claims.
- **Zero-LibTorch deployment ecosystem:** `export_tbnn_openfoam.py` serializes trained closures, sanitized normalization statistics, and ensemble UQ heads into TorchScript and a portable JSON ABI v1.1 contract (`tbnn_weights.json`) consumed directly by two companion repositories: `cfd-kernels-rs` (Rust PyO3/C-ABI `float64` inference kernels) and `cfd-openfoam-tbnn` (OpenFOAM-11 C++17 `RASModel` solvers with optional Rust and LibTorch backends).

# Acknowledgements

The author acknowledges Ryley McConkey, Eugene Yee, and Fue-Sang Lien (University of Waterloo) for releasing the curated DNS/LES turbulence modeling dataset under CC BY 4.0, as well as the PyTorch, Hydra, OpenFOAM, and Rust open-source communities whose tools underpin this ecosystem.

# References
