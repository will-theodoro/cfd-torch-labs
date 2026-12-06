# CFD Torch Labs

An extensible scientific research laboratory for **Computational Fluid Dynamics (CFD)** and **Scientific Machine Learning (SciML)** in **PyTorch**, structured around two complementary research tracks and a plugin registry designed to incorporate new methods cleanly:

1. **Track 1 — Laminar Navier-Stokes & PINNs (Foundations & V&V):** 2D steady incompressible Lid-Driven Cavity solved with Physics-Informed Neural Networks (`primitive` and exact divergence-free `streamfunction` formulations), analytically verified via **Kovasznay (1948)** and quantitatively validated against **Ghia, Ghia & Shin (1982)**.
2. **Track 2 — RANS Turbulence Modeling & TBNN Evolution (Ling et al., 2016 → Modern Extensions):** 3D Reynolds-stress anisotropy ($b_{ij}$) closure built on the **Pope (1975)** 5-invariant / 10-tensor integrity basis, the **Wu, Xiao & Paterson (2018)** 47-invariant integrity basis ($\{S, R, A_p, A_k\}$), **Lumley/Banerjee realizability & barycentric map**, **Uncertainty Quantification (Heteroscedastic & Deep Ensemble TBNN)**, **McConkey et al. (2021) Kaggle dataset ingestion**, and a PyTorch-native ***a posteriori* 2D square-duct secondary-flow RANS solver** reproducing Prandtl's 8 corner vortices.

---

## Extensible Multi-Method Architecture

Both tracks share method-agnostic scientific infrastructure (`src/core/registry.py`, `src/utils/reproducibility.py`, provenance logging, automated mathematical verification in `float64`, and CI):

```text
cfd-torch-labs/
├── configs/
│   ├── default.yaml                          # Track 1: Re=100 Cavity PINN (primitive, Modified MLP)
│   ├── cavity_re100_streamfunction.yaml      # Track 1: Re=100 divergence-free streamfunction PINN
│   ├── cavity_re400.yaml                     # Track 1: Re=400 Cavity PINN with Fourier features
│   └── tbnn/
│       ├── ling2016_duct_synthetic.yaml      # Track 2: Classic Ling et al. (2016) 8x30 TBNN
│       ├── residual_tbnn_realizable.yaml     # Track 2: Post-2016 ResidualTBNN + Wu (2018) + realizability
│       ├── wu2018_47inv_ensemble_uq.yaml     # Track 2: Wu (2018) 47 inv + Deep Ensemble UQ + a posteriori
│       ├── ling2016_square_duct_npz.yaml     # Track 2: Template for real McConkey/Kaggle (Pope 5 inv)
│       └── mcconkey_wu2018_uq_npz.yaml       # Track 2: Template for real McConkey/Kaggle (Wu 47 inv + UQ)
├── src/
│   ├── core/
│   │   └── registry.py                       # MODEL_REGISTRY & METHOD_REGISTRY for plugging in new methods
│   ├── physics/
│   │   ├── navier_stokes.py                  # 2D incompressible NS residuals, vorticity, Kovasznay exact solution
│   │   └── turbulence/
│   │       ├── kinematics.py                 # gradU (d_j U_i) -> (S, R), OpenFOAM transpose, Ling/Wu scaling
│   │       ├── pope_basis.py                 # Pope (1975) 5 invariants & 10 equivariant basis tensors
│   │       ├── wu2018_invariants.py          # Wu, Xiao & Paterson (2018) 47 invariants {S, R, A_p, A_k}
│   │       └── realizability.py              # Eigenvalues, Lumley/Banerjee barycentric map, projection & loss
│   ├── models/
│   │   ├── pinn.py                           # CFDNet (MLP / Modified MLP / Fourier / Xavier init)
│   │   ├── tbnn.py                           # BoussinesqBaseline, LingTBNN (2016), ResidualTBNN (post-2016)
│   │   └── tbnn_uq.py                        # HeteroscedasticTBNN & DeepEnsembleTBNN (epistemic + aleatoric UQ)
│   ├── solvers/
│   │   └── duct_secondary_rans.py            # PyTorch a posteriori 2D square-duct secondary-flow RANS solver
│   ├── io/
│   │   └── openfoam.py                       # Cross-platform OpenFOAM ASCII field reader/writer
│   ├── data/
│   │   ├── dataset.py                        # PINN Sobol, LHS, uniform collocation & independent BC sampling
│   │   └── turbulence_dataset.py             # Square-duct synthetic generator & McConkey/OpenFOAM .npz loader
│   ├── benchmarks/
│   │   ├── ghia1982.py                       # Ghia, Ghia & Shin (1982) tables (Re=100, 400, 1000) & vortex core
│   │   └── duct_anisotropy.py                # A priori b_ij metrics, UQ calibration & vorticity source term
│   ├── utils/
│   │   ├── reproducibility.py                # Seeding, device/dtype resolution, provenance metadata
│   │   ├── visualization.py                  # 2x2 CFD dashboard, Ghia comparison, ParaView VTK export
│   │   └── tbnn_visualization.py             # Barycentric triangle, parity, UQ calibration & a posteriori vortices
│   ├── config.py / tbnn_config.py            # Validated YAML configuration schemas
│   ├── evaluation.py / tbnn_pipeline.py      # Reproducible training & evaluation engines
├── run.py                                    # Unified CLI dispatcher (`--method pinn|tbnn`, `--list-methods`)
├── train.py / eval.py                        # Track 1 (PINN) CLIs
├── train_tbnn.py / eval_tbnn.py              # Track 2 (TBNN) CLIs
├── tests/                                    # 53 verification & unit tests (Kovasznay, SO(3) 47-inv, UQ, DST Poisson)
├── docs/                                     # Conceptual fluid mechanics, mathematics & TBNN mindmaps (PT-BR)
└── scripts/
    ├── download_kaggle_dataset.py            # Cross-platform (Win/Linux/macOS) Kaggle dataset downloader
    ├── prepare_mcconkey_duct.py              # McConkey et al. (2021) Kaggle .npy/.csv -> .npz ingestion CLI
    ├── export_tbnn_openfoam.py               # Export TBNN -> TorchScript (OpenFOAM/LibTorch) & JSON (Rust/C++)
    └── benchmark_gpu.py                      # Cross-platform CPU vs CUDA / Apple MPS micro-benchmark
```

### Adding a New Method or Model
- **New turbulence closure (e.g., Wu 2018 extended invariants, Bayesian TBNN, GNN):** subclass `BaseTBNN` in `src/models/` and decorate with `@MODEL_REGISTRY.register("my_model")`.
- **New CFD solver / SciML family (e.g., FNO, DeepONet, differentiable RANS):** register a runner function with `@METHOD_REGISTRY.register("my_method")` to expose it automatically via `run.py --method my_method`.

---

## Verified Benchmark Results (NVIDIA RTX 3050 Laptop GPU)

### Track 1 — Lid-Driven Cavity PINN ($Re = 100$, `configs/default.yaml`)

| Metric | PINN (`default.yaml`) | Ghia et al. (1982) | Error |
| :--- | :---: | :---: | :---: |
| Centerline $u(0.5, y)$ | — | Table I (17 stations) | **1.07% rel. $L_2$** (MAE `0.0037`) |
| Centerline $v(x, 0.5)$ | — | Table II (17 stations) | **2.96% rel. $L_2$** (MAE `0.0031`) |
| Primary vortex $(x_c, y_c)$ | `(0.6142, 0.7402)` | `(0.6172, 0.7344)` | `0.0065` Euclidean |
| Primary vortex $\psi_{\min}$ | `-0.10030` | `-0.10342` | `3.0%` |
| Interior PDE residual (RMS) | `0.0248` (`median 0.0146`) | `0` | — |

### Track 2 — Square Duct TBNN Evolution (Leave-$Re$-Out: Train $Re \in \{1800, 2500, 3500\}$ → Test $Re = 2000$)

| Model | Invariants & Regularization | Test Frob. RMSE | Reduction vs. Boussinesq | $b_{22}-b_{33}$ $R^2$ | *A Posteriori* $|V_{\text{sec}}|$ Rel. $L_2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `BoussinesqBaseline` | Linear ($C_\mu = 0.09$) | `0.1043` | — | `~0.0` | `96.11%` *(fails vortices)* |
| **`LingTBNN` (2016)** | Pope 5 inv (`ling2016`), 8×30 Tanh | `0.02386` | **94.4%** | `0.9726` | — |
| **`ResidualTBNN` (Post-2016)** | Pope 5 inv (`wu2018`) + $\mathcal{L}_{\text{real}}$ | `0.00344` | **96.3%** | `0.9992` | — |
| **`DeepEnsembleTBNN` (Wu 47 + UQ)** | **Wu 47 inv** + M=5 $\beta$-NLL + $\mathcal{L}_{\text{real}}$ | **`0.00342`** | **96.7%** | **`0.9994`** | **`2.01%`** *(8 vortices recovered)* |

---

## Installation (`uv`)

```bash
git clone git@github.com:will-theodoro/cfd-torch-labs.git
cd cfd-torch-labs
uv sync --group dev
```

*(On Windows, `pyproject.toml` automatically resolves CUDA-enabled PyTorch wheels via the configured `pytorch-cu132` index.)*

---

## Usage

### Unified Multi-Method CLI (`run.py`)
```bash
# List all registered CFD methods and models
uv run python run.py --list-methods

# Track 1: Laminar Lid-Driven Cavity PINN (Adam + L-BFGS + Ghia 1982 validation)
uv run python run.py --method pinn --config configs/default.yaml

# Track 2: Classic Ling et al. (2016) TBNN on leave-Re-out square duct
uv run python run.py --method tbnn --config configs/tbnn/ling2016_duct_synthetic.yaml

# Track 2: Post-2016 ResidualTBNN (Wu 2018 scaling + differentiable realizability loss)
uv run python run.py --method tbnn --config configs/tbnn/residual_tbnn_realizable.yaml

# Track 2: Wu (2018) 47 invariants + Deep Ensemble UQ + a posteriori square-duct RANS solver
uv run python run.py --method tbnn --config configs/tbnn/wu2018_47inv_ensemble_uq.yaml
```

### Real McConkey et al. (2021) Kaggle Square-Duct Dataset (Windows / Linux / macOS)
Datasets are never committed to Git. Use the cross-platform Python downloader (requires `KAGGLE_USERNAME`/`KAGGLE_KEY` env vars or `~/.kaggle/kaggle.json`):
```bash
# List curated Kaggle CFD datasets
uv run python scripts/download_kaggle_dataset.py --list

# Download and preprocess McConkey et al. (2021) square duct cases in one cross-platform command
uv run python scripts/download_kaggle_dataset.py --dataset mcconkey-turbulence --prepare-duct

# Train Wu (2018) 47-invariant Deep Ensemble TBNN on real McConkey DNS/RANS cases
uv run python run.py --method tbnn --config configs/tbnn/mcconkey_wu2018_uq_npz.yaml
```

### OpenFOAM & Native C++ / Rust Model Export
Export any trained TBNN checkpoint to **TorchScript** (`tbnn_openfoam.pt` for LibTorch/OpenFOAM `tbnnFoam`) and **portable JSON** (`tbnn_weights.json` for zero-dependency Rust/C++ extensions):
```bash
uv run python scripts/export_tbnn_openfoam.py --checkpoint outputs/runs/<tbnn_run>/checkpoints/best.pt
```

### Standalone Checkpoint Evaluation
```bash
uv run python eval.py --checkpoint outputs/runs/<pinn_run>/checkpoints/best.pt
uv run python eval_tbnn.py --checkpoint outputs/runs/<tbnn_run>/checkpoints/best.pt
```

### Scientific Verification Suite & Linter
```bash
uv run ruff check .
uv run pytest -v
```

---

## Roadmap

- [x] Method-agnostic registry (`MODEL_REGISTRY` / `METHOD_REGISTRY`) & unified `run.py` CLI
- [x] Track 1: Verified 2D NS PINN (`primitive` & `streamfunction`), Adam + L-BFGS, Ghia (1982) V&V, ParaView `.vtk`
- [x] Track 2: Pope (1975) 5 invariants & 10 $SO(3)$-equivariant basis tensors, Lumley/Banerjee realizability & barycentric map
- [x] Track 2: `BoussinesqBaseline`, `LingTBNN` (2016), and `ResidualTBNN` (Boussinesq-anchored + Wu 2018 scaling + $\mathcal{L}_{\text{real}}$)
- [x] Real DNS/RANS data preprocessing CLI for McConkey et al. (2021) Kaggle dataset (`scripts/prepare_mcconkey_duct.py`)
- [x] Extended 47-invariant integrity basis (Wu, Xiao & Paterson 2018 with $\nabla p, \nabla k$) & UQ (`HeteroscedasticTBNN` + `DeepEnsembleTBNN`)
- [x] *A posteriori* 2D square-duct secondary-flow RANS solver in PyTorch (`src/solvers/duct_secondary_rans.py`)
- [ ] OpenFOAM (`tbnnFoam`) C++/TorchScript weight export & coupled 3D case validation
- [ ] Track 3: Neural Operators (FNO / DeepONet) & transient turbulent flows
