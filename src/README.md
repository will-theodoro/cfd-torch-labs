# `src/` Architecture & Design Rationale

This package is structured to separate **invariant physical laws**, **chronological closure generations**, **numerical PDE solvers**, and **reproducible experiment pipelines** so researchers can extend or benchmark any generation from Ling et al. (2016) through 2026 without duplicating boilerplate or breaking mathematical invariants.

## Directory Responsibilities

| Package | Responsibility | Design Rule |
| :--- | :--- | :--- |
| `src/core/` | `MODEL_REGISTRY` & `METHOD_REGISTRY` | All new models and experiment methods register here cleanly without editing CLI dispatchers. |
| `src/physics/` | Method-agnostic PDEs (`navier_stokes.py`) and 3D RANS kinematics (`turbulence/`): Pope-5/10, Wu-47, Lumley/Banerjee realizability, conservative implicit/explicit splitting, Wu (2019) optimal eddy viscosity ($\nu_t^*$) | Pure mathematical operators; **no training loops**; every operator must pass `float64` analytical & $SO(3)$ symmetry tests (`< 1e-11`). |
| `src/data/` | PINN collocation samplers (`pinn_sampler.py`), multi-geometry `TurbulenceCase`, physical split validation & inverse-geometry balancing (`turbulence_dataset.py`), future mesh graph builders (`mesh_graph.py`) | Enforce strictly physical splits (**Leave-Re-Out** / **Leave-Geometry-Out**), never random cell-level splits. |
| `src/models/pinn/` | Track 1 PINN architectures (`CFDNet`: MLP, Modified MLP, Fourier embeddings) | Smooth $C^\infty$ activations only (`tanh`, `silu`, `gelu`) for 2nd/3rd-order autograd safety. |
| `src/models/turbulence/` | Track 2 chronological closures: `base.py` (Gen 0), `ling2016.py` (Gen 1), `wu2018_residual.py`, `wu2019_optimal_nut.py` & `uq_ensemble.py` (Gen 2), plus upcoming `sparta.py` (Gen 3), `graph_tbnn.py` (Gen 4), `fiml.py` (Gen 5) | Every closure inherits `BaseTBNN` (or a registered closure interface) and guarantees frame objectivity by construction. |
| `src/solvers/` | PyTorch PDE solvers (`duct_secondary_rans.py`, upcoming stretched-mesh differentiable RANS) | Operates in `float64` with explicit PDE residual stopping criteria and zero double-counting of linear eddy viscosity. |
| `src/pipelines/` | Typed Hydra + OmegaConf configs (`hydra_utils.py`, `pinn_config.py`, `tbnn_config.py`), vectorized runners (`pinn_evaluation.py`, `tbnn_runner.py`), and cross-generation `benchmark_suite.py` | Captures full run provenance (resolved YAML SHA-256, git SHA, seed, device, splits) for one-command reproduction. |
| `src/benchmarks/` | Standardized evaluation metrics (Ghia 1982 cavity, anisotropy Frobenius RMSE, Wu 2019 conditioning diagnostics, 5-DoF UQ calibration, longitudinal vorticity source term) | Shared across all generations so comparisons remain strictly apples-to-apples. |
| `src/io/` | OpenFOAM ASCII field parser/writer + optional `cfd_kernels_rs` Rust accelerator bridge | Translates OpenFOAM `fvc::grad(U)` transpose at the I/O boundary only. |
| `src/utils/` | Reproducibility (`resolve_device`, seeding, provenance metadata) and scientific plotting (Matplotlib + VTK) | Device-agnostic (`cuda` / `mps` `float32` / `cpu` `float64`). |

## Adding a New Turbulence Closure Generation
1. Implement your model in `src/models/turbulence/<generation>.py` and decorate it with `@MODEL_REGISTRY.register("<name>")`.
2. Re-export it in `src/models/turbulence/__init__.py` and wire any new hyperparameters in `src/pipelines/tbnn_config.py`.
3. Add a reproducible YAML config in `configs/turbulence/genX_<name>/` and reference it in `configs/turbulence/suites/`.
4. Add `float64` $SO(3)$ equivariance, symmetry, tracelessness, and realizability tests under `tests/models/` or `tests/physics/`.

> Legacy import paths (`src.models.tbnn`, `src.models.tbnn_uq`, `src.tbnn_config`, `src.tbnn_pipeline`, `src.config`, `src.evaluation`, `src.data.dataset`) are retained as thin compatibility re-exports.
