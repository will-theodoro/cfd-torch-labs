# Reproducibility Cookbook — Scenario-by-Scenario Execution Guide

This guide explains **exactly how to set up the environment from scratch and reproduce every benchmark, figure, export artifact, and verification gate** in `cfd-torch-labs` (and its companion native repositories `cfd-kernels-rs` and `cfd-openfoam-tbnn`).

---

## 0. Environment Setup From Scratch

`cfd-torch-labs` uses [`uv`](https://docs.astral.sh/uv/) for fast, deterministic Python environment management (Python 3.11 or 3.12).

### 1. Install `uv`
```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone and Install Dependencies
```bash
git clone https://github.com/will-theodoro/cfd-torch-labs.git
cd cfd-torch-labs
uv sync --group dev

# Or without uv (standard PEP 517 editable install via pip):
# python -m venv .venv && source .venv/bin/activate
# pip install -e ".[notebooks]" pytest ruff
```

> **Device & Precision Notes:**
> - **NVIDIA CUDA (Windows/Linux):** Automatically selected when `--device auto` is used. Supports both `float32` training and `float64` verification.
> - **CPU (Linux/Windows/macOS):** Supported everywhere (`--device cpu`) with full `float64` precision. On headless Linux CI machines without a GPU, you can install lightweight CPU-only PyTorch wheels via `uv pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0"`.
> - **Apple Silicon (`--device mps`):** Supported for `float32` training only. Apple MPS does not support `float64`, so run mathematical verification tests (`pytest`) on `cpu` or `cuda`.

### 3. Verify Your Installation
```bash
# Confirm registered methods and turbulence closure models
uv run python run.py --list-methods

# Quick CPU/CUDA throughput check
uv run python scripts/benchmark_gpu.py

# Optional: launch the 9 interactive Jupyter / Google Colab walkthrough notebooks
uv pip install jupyterlab
uv run jupyter lab notebooks/
```
*(See [`notebooks/README.md`](../notebooks/README.md) for direct Google Colab links and `MODE = "quick"` vs `"full"` instructions.)*

---

## Scenario 1 — Mathematical Verification & Zero-Download Synthetic Suite

Use this scenario to verify all physics operators, $SO(3)$ equivariance, Lumley realizability, conservative $g^{(1)} > 0$ implicit/explicit splitting, and the full TBNN training pipeline **without downloading external datasets**.

### Step 1: Run the `float64` Verification & Unit Test Suite (99 Tests)
```bash
uv run ruff check .
uv run pytest -v
```
Expected result: `All checks passed!` and `99 passed` on CUDA (or `98 passed, 1 skipped` on CPU-only hosts where `test_tbnn_cuda_vram_budget` is skipped) across `tests/physics/`, `tests/models/`, `tests/solvers/`, and `tests/integration/` (including full stretched-solver MMS + Roache GCI, analytical 3×3 eigensolver parity/`gradcheck`, uniform-solver split invariance, 5-DoF split-conformal UQ, paired multi-seed stats, CUDA VRAM zero-leak guard, and automated structural + live execution tests for `notebooks/`).

### Step 2: Run a Single Synthetic TBNN Generation
```bash
# Gen 0 — Linear Boussinesq baseline (exact V = W = 0 secondary flow)
uv run python run.py --method tbnn --config configs/turbulence/gen0_baselines/boussinesq_duct_synthetic.yaml

# Gen 1 — Classic Ling, Kurzawski & Templeton (2016) (Pope-5 + 8x30 MLP)
uv run python run.py --method tbnn --config configs/turbulence/gen1_ling2016/ling2016_duct_synthetic.yaml

# Gen 2 — Wu (2018) 47 invariants + Deep Ensemble UQ + 2D DST-I a posteriori duct solver
uv run python run.py --method tbnn --config configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_synthetic.yaml
```

### Step 3: Run the Full Synthetic Cross-Generation Suite (or Compose via Hydra CLI)
```bash
# Multi-generation suite (unified JSON/CSV/Markdown table)
uv run python scripts/run_benchmark_suite.py \
  --suite configs/turbulence/suites/leave_re_out_duct_synthetic.yaml

# Or compose any Hydra groups + CLI overrides / multirun sweeps on the fly:
uv run python run.py --method tbnn dataset=duct_synthetic features=wu2018_wu47 model=residual_tbnn training.epochs=60
uv run python run.py --method tbnn --print-config dataset=mcconkey_duct features=wu2018_wu47 model=ensemble_tbnn
uv run python run.py --method tbnn --multirun seed=42,123 training.lr=1e-3,2e-3
```
*(Add `--epochs 5 --disable-aposteriori` for a 10-second smoke test on CPU.)*

Outputs are written to `outputs/runs/suite_leave_re_out_duct_synthetic_<timestamp>/`:
- `suite_summary.md` — ready-to-read comparison table across generations;
- `suite_summary.csv` & `suite_summary.json` — full metrics, YAML SHA-256 hashes, seed, device, and git commit SHA.

> **Important methodological note:** Synthetic runs evaluate on `generate_synthetic_square_duct_case` to verify constitutive-law recovery, realizability, UQ calibration, and Wu (2018) implicit/explicit coupling. For physical turbulence-modeling claims, use **Scenario 2** below.

---

## Scenario 2 — Real McConkey et al. (2021) Square-Duct DNS Benchmark

Reproduces the **Leave-Re-Out** real DNS results reported in the root `README.md` (trained on $Re \in \{1100, 1500, 1800, 2600, 3500\}$, validated on $Re = 2900$, tested on unseen $Re = 2000$ on the real wall-stretched $96 \times 96$ mesh).

### Step 1: Configure Kaggle CLI 2.x Authentication
Install the Kaggle CLI (`uv pip install kaggle`) and create an API token from your Kaggle account settings:
- **Kaggle CLI 2.x (recommended):** save your token to `~/.kaggle/access_token` (or export `KAGGLE_API_TOKEN`).
- **Legacy Kaggle CLI:** save `~/.kaggle/kaggle.json` (`{"username": "...", "key": "..."}`).

### Step 2: Download Only the Required CSVs (~850 MB) and Convert to `.npz`
```bash
# Option A — Direct Kaggle CLI + preparation script (recommended)
kaggle datasets download -d ryleymcconkey/ml-turbulence-dataset -f REF.csv -p data/raw/mcconkey --unzip
kaggle datasets download -d ryleymcconkey/ml-turbulence-dataset -f komegasst.csv -p data/raw/mcconkey --unzip

uv run python scripts/data/prepare_mcconkey_duct.py \
  --raw-dir data/raw/mcconkey \
  --output-dir data/processed/square_duct \
  --rans-model komegasst

# Option B — Single Python wrapper (delegates to kaggle CLI + records manifest.json + prepares .npz)
uv run python scripts/data/download_kaggle_dataset.py --dataset mcconkey-turbulence --prepare-duct
```
Verify that `data/processed/square_duct/duct_Re1100.npz` through `duct_Re3500.npz` (16 cases, 9,216 cells each) were created.

### Step 3: Train & Evaluate Real DNS Closures (Leave-Re-Out & Leave-Geometry-Out)
Run a single generation on `square_duct` (Leave-Re-Out):
```bash
# Gen 1 — Ling et al. (2016) on real McConkey DNS
uv run python run.py --method tbnn \
  --config configs/turbulence/gen1_ling2016/ling2016_mcconkey_duct.yaml

# Gen 2 — Wu (2018) 47-invariant DeepEnsembleTBNN + UQ on real McConkey DNS
uv run python run.py --method tbnn \
  --config configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_mcconkey_duct.yaml
```
Or convert **all 38 McConkey cases across all 6 flow families** (29 cases in 5 families from McConkey et al. 2021 + 9 `flat_plate` cases from McConkey et al. 2024, arXiv:2406.11603) and run the **5-seed Leave-Geometry-Out & controlled ablation** benchmark on 100% unseen separated `periodic_hills`:
```bash
# Convert all 6 flow families from the same downloaded CSV pair
uv run python scripts/data/prepare_mcconkey_all.py \
  --raw-dir data/raw/mcconkey \
  --output-dir data/processed \
  --rans-model komegasst

# Run Wu (2019) Optimal Eddy-Viscosity TBNN on unseen Periodic Hills
uv run python run.py --method tbnn \
  --config configs/turbulence/gen2_wu2018_2019_uq/wu2019_optimal_nut_mcconkey_lgo_hills.yaml

# Or reproduce the full cross-generation Leave-Geometry-Out table (Gen 1 -> Gen 2c) in one command:
uv run python scripts/run_benchmark_suite.py \
  --suite configs/turbulence/suites/leave_geometry_out_mcconkey_hills.yaml
```

### Step 4: Inspect Generated Artifacts
Inside each run directory (`outputs/runs/<experiment>_<timestamp>/`):
- `metrics.json` — Frobenius RMSE, Boussinesq baseline comparison, $R^2(b_{22}-b_{33})$, raw/final realizability violation rates, and 5-DoF UQ coverage/correlation.
- `checkpoints/best.pt` — best validation checkpoint (selected strictly on `val_files`, never test).
- `figures/` — `barycentric_map.png`, `anisotropy_parity.png`, `uq_diagnostics.png`, `duct_anisotropy_section_*.png`, `training_history.png`.

---

## Scenario 3 — Track 1: 2D Lid-Driven Cavity PINN (Ghia et al., 1982)

Reproduces the 2D steady incompressible Navier-Stokes PINN validation against Ghia, Ghia & Shin (1982).

### Step 1: Train the PINN
```bash
# Re = 100 primitive (u, v, p) formulation with Modified MLP (Adam -> L-BFGS)
uv run python run.py --method pinn --config configs/pinn/cavity_re100_primitive.yaml

# Re = 100 exact divergence-free streamfunction (psi, p) formulation
uv run python run.py --method pinn --config configs/pinn/cavity_re100_streamfunction.yaml

# Re = 400 cavity with Fourier feature embeddings
uv run python run.py --method pinn --config configs/pinn/cavity_re400.yaml
```

### Step 2: Re-Evaluate a Saved Checkpoint & Inspect ParaView Export
```bash
uv run python run.py --method pinn \
  --checkpoint outputs/runs/<pinn_run>/checkpoints/best.pt
```
Outputs inside `outputs/runs/<pinn_run>/`:
- `metrics.json` — centerline $u(0.5, y)$ & $v(x, 0.5)$ relative $L_2$/MAE vs Ghia (1982), primary vortex center $(x_c, y_c)$ & $\psi_{\min}$, PDE continuity/momentum residuals.
- `figures/` — `cfd_dashboard.png`, `ghia_comparison.png`, `velocity_magnitude.png`, `training_history.png`.
- `fields.vtk` — structured grid export ready to open directly in **ParaView**.

---

## Scenario 4 — Checkpoint Evaluation, OpenFOAM Case Inference & Native C++/Rust Export

Use this workflow to take any trained TBNN checkpoint from PyTorch to **OpenFOAM-11** (`cfd-openfoam-tbnn`) and/or **Rust** (`cfd-kernels-rs`) with zero Python dependency at solver runtime.

### Step 1: Re-Evaluate Any Saved TBNN Checkpoint
```bash
uv run python run.py --method tbnn \
  --checkpoint outputs/runs/<tbnn_run>/checkpoints/best.pt \
  --device auto
```

### Step 2: Run *A Priori* Inference Directly on an OpenFOAM ASCII Time Directory
Requires an OpenFOAM time directory (e.g., `case/1000/`) containing `gradU`, `k`, and `epsilon` (or `omega`, plus `gradp`, `gradk`, `U` for `wu47` models):
```bash
uv run python scripts/openfoam/predict_openfoam_case.py \
  --checkpoint outputs/runs/<tbnn_run>/checkpoints/best.pt \
  --time-dir path/to/openfoam_case/1000
```
Writes native OpenFOAM ASCII fields `b_tbnn`, `R_tbnn`, and `nut_tbnn` back into the case directory (handling OpenFOAM's `fvc::grad(U)` transpose automatically).

### Step 3: Export to Portable JSON ABI v1.1 & TorchScript
```bash
uv run python scripts/openfoam/export_tbnn_openfoam.py \
  --checkpoint outputs/runs/<tbnn_run>/checkpoints/best.pt
```
Produces:
- `tbnn_weights.json` (**JSON ABI v1.1**): weights, normalization statistics, `wu2018`/`pope5` metadata, and Deep Ensemble UQ heads — consumed natively by both [`cfd-kernels-rs`](https://github.com/will-theodoro/cfd-kernels-rs) (`TbnnModel.from_json` / C-ABI) and [`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn) (`tbnnEngine` C++17 or opt-in `USE_RUST_KERNELS=1`).
- `tbnn_openfoam.pt` (**TorchScript**): optional LibTorch artifact when building `cfd-openfoam-tbnn` with `USE_LIBTORCH=1`.

### Step 4: Plug Into `cfd-openfoam-tbnn` (Linux / Docker with OpenFOAM-11)
```bash
git clone https://github.com/will-theodoro/cfd-openfoam-tbnn.git
cd cfd-openfoam-tbnn

# Default standalone C++17 build (no external dependencies)
./Allwmake

# Optional: enable the Rust C-ABI backend (downloads verified GitHub Release tarball)
USE_RUST_KERNELS=1 ./Allwmake
```
Copy your exported `tbnn_weights.json` into the OpenFOAM case's `constant/` directory and run `tbnnFoam` (*a priori*) or `foamRun` with `RASModel tbnnNonlinearKE` (*a posteriori*).

---

## Scenario 5 — Using `cfd-torch-labs` as a Research Base for a New Closure

To implement and benchmark a new turbulence closure against Gen 0–2 on identical splits:

1. **Implement & Register the Model:** Add a module under `src/models/turbulence/<my_closure>.py` inheriting `BaseTBNN` and decorated with `@MODEL_REGISTRY.register("my_closure")`, then re-export it in `src/models/turbulence/__init__.py`.
2. **Create a Reproducible YAML Config:** Add `configs/turbulence/<generation>/<my_experiment>.yaml` specifying exact splits, scaling, invariant set, seed, and training hyperparameters.
3. **Add Mandatory `float64` Verification Tests:** Add tests under `tests/models/` or `tests/physics/` verifying symmetry, tracelessness, $SO(3)$ equivariance (`< 1e-11` in `float64`), and Lumley realizability.
4. **Compare Side-by-Side:** Append your config to a manifest in `configs/turbulence/suites/` and run `uv run python scripts/run_benchmark_suite.py --suite <manifest.yaml>`.

---

## Quick Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `ValueError: dataset.val_reynolds must be non-empty` | Anti-leakage guard preventing test-set selection | Specify a held-out `val_reynolds` or `val_files` separate from `test_*`. |
| `[A Posteriori WARNING] Solver did NOT converge` | 2D stretched-mesh $96 \times 96$ solver hit `aposteriori_max_iter` before reaching `aposteriori_tol` | Increase `training.aposteriori_max_iter` (e.g. `12000` for real $96 \times 96$ duct DNS) or run full 3D RANS via `cfd-openfoam-tbnn`. |
| CUDA Out-Of-Memory on 4–6 GB GPUs | Large `batch_size` on `ensemble_tbnn` | Lower `training.batch_size` (e.g., `1024` → `512`) or run with `--device cpu`. |
| `float64` error on macOS MPS | Apple Metal backend does not support `float64` | Pass `--device cpu` when running `pytest` or `float64` configs. |
| `kaggle: command not found` | Kaggle CLI not installed in active `.venv` | Run `uv pip install kaggle` and verify `~/.kaggle/access_token`. |
