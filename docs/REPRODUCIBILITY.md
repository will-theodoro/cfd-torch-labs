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

### Step 1: Run the `float64` Verification & Unit Test Suite
```bash
uv run ruff check .
uv run pytest -v
```
Expected result: `All checks passed!` and all collected tests passing on CUDA (with only the CUDA-only telemetry/VRAM guards skipped on CPU-only hosts; run `uv run pytest --collect-only -q` for the live test count) across `tests/physics/`, `tests/models/`, `tests/solvers/`, `tests/utils/`, `tests/docs/`, and `tests/integration/` (including full stretched-solver MMS + Roache GCI, analytical 3×3 eigensolver parity/`gradcheck`, $C^\infty$ hard spectral Lumley realizability with Haar/Mezzadri $O(3)$ tests, degenerate invariant std sanitization, uniform-solver split invariance, 5-DoF split-conformal UQ, paired multi-seed stats, CPU/CUDA hardware telemetry + zero-leak guards, scientific card consistency, and automated structural + live execution tests for `notebooks/`).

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
- `hardware_telemetry.json` — wall-clock timing, `ms_per_epoch`, CPU `tracemalloc` peak, process RSS delta/slope, and CUDA peak/reserved VRAM.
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

## Registered Models Summary

The table below covers every entry in `MODEL_REGISTRY` (`src/core/registry.py:47`, `[code]`) plus the two non-learned linear baselines evaluated alongside them in `src/benchmarks/duct_anisotropy.py:130-169` `[code]`. Trainable parameter counts (`[measured]`) were computed at default class hyperparameters (`hidden_dim=30, num_layers=8` for `ling_tbnn`; `hidden_dim=64, num_blocks=4` for residual/UQ/Wu-2019/Gen-5 models; `ensemble_size=5` for `ensemble_tbnn`) using:

```bash
uv run --no-sync python -c "import src.models.turbulence; from src.core.registry import MODEL_REGISTRY; [print(f'{k:22s} | {MODEL_REGISTRY.get(k).__name__:22s} | def={sum(p.numel() for p in MODEL_REGISTRY.get(k)().parameters()):7d} | pope5={sum(p.numel() for p in MODEL_REGISTRY.get(k)(n_invariants=5).parameters()):7d} | wu47={sum(p.numel() for p in MODEL_REGISTRY.get(k)(n_invariants=47).parameters()):7d} | real={MODEL_REGISTRY.get(k)().realizability_mode}') for k in MODEL_REGISTRY.list()]"
```

| model | class | features | params `[measured]` | symmetry (`O(3)` vs `SO(3)`) | realizability mode | Rust/OpenFOAM ABI support |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Exact Boussinesq` *(baseline)* | Analytical ($b = -C_\mu (k/\varepsilon) S$, `src/benchmarks/duct_anisotropy.py:133` `[code]`) | `S_hat` only ($C_\mu = 0.09$) | `0` `[code]` | Static $O(3)$ ($\det Q = \pm 1$) `[code]` | None (post-hoc check only) `[code]` | Native analytical / trivial baseline |
| `SST nut_rans` *(baseline)* | Frozen RANS field ($b = -(\nu_{t,\text{RANS}}/k) S$, `src/benchmarks/duct_anisotropy.py:143` `[code]`) | `nut_rans`, `k`, `S` | `0` `[code]` | Static $O(3)$ ($\det Q = \pm 1$) `[code]` | None (post-hoc check only) `[code]` | Native OpenFOAM `kOmegaSST` field `[code]` |
| `boussinesq` | `BoussinesqBaseline` (`src/models/turbulence/base.py:127` `[code]`) | `pope5` or `wu47` (ignored; uses $T^{(1)}$) | `0` (default / `pope5` / `wu47`) | Static $O(3)$ ($\det Q = \pm 1$) `[code]` | Default `"none"` (supports `"project"`, `"hard_spectral"`) `[code]` | TorchScript + JSON ABI v1.1 (`scripts/openfoam/export_tbnn_openfoam.py:136-217` `[code]`) |
| `ling_tbnn` | `LingTBNN` (`src/models/turbulence/ling2016.py:12` `[code]`) | Default `pope5`; ablation `wu47` | `7,000` (`pope5`) / `8,260` (`wu47`) | Static $O(3)$ (`pope5`); $SO(3)$ (`wu47`: 27 even / 20 odd under $O(3)\setminus SO(3)$, `src/physics/turbulence/wu2018_invariants.py:14-17` `[code]`) | Default `"none"` (*Baseline Exception*; supports `"project"`, `"hard_spectral"`) `[code]` | TorchScript + JSON ABI v1.1 (`scripts/openfoam/export_tbnn_openfoam.py:136-217` `[code]`) |
| `residual_tbnn` | `ResidualTBNN` (`src/models/turbulence/wu2018_residual.py:28` `[code]`) | `pope5` or `wu47` | `34,954` (`pope5`) / `37,642` (`wu47`) | Static $O(3)$ (`pope5`); $SO(3)$ (`wu47`) `[code]` | Default `"none"` (supports `"project"`, `"hard_spectral"`) `[code]` | TorchScript + JSON ABI v1.1 (`scripts/openfoam/export_tbnn_openfoam.py:136-217` `[code]`) |
| `wu2019_optimal_nut` | `Wu2019OptimalNutTBNN` (`src/models/turbulence/wu2019_optimal_nut.py:26` `[code]`) | Default `wu47` (supports `pope5`) | `37,642` (`wu47` default) / `34,954` (`pope5`) | $SO(3)$ (`wu47`); Static $O(3)$ (`pope5`) `[code]` | Default `"none"` (supports `"project"`, `"hard_spectral"`) `[code]` | TorchScript + JSON `state_dict` exported (`scripts/openfoam/export_tbnn_openfoam.py:181-213` `[code]`); native external C++/Rust dual-head Gram–Schmidt dispatch `[unverified]` |
| `heteroscedastic_tbnn` | `HeteroscedasticTBNN` (`src/models/turbulence/uq_ensemble.py:31` `[code]`) | `pope5` or `wu47` | `35,019` (`pope5`) / `37,707` (`wu47`) | Static $O(3)$ (`pope5`); $SO(3)$ (`wu47`) `[code]` | Default `"none"` (supports `"project"`, `"hard_spectral"`) `[code]` | TorchScript + JSON ABI v1.1 (`min_log_var`/`max_log_var` serialized, `scripts/openfoam/export_tbnn_openfoam.py:186-211` `[code]`) |
| `ensemble_tbnn` | `DeepEnsembleTBNN` (`src/models/turbulence/uq_ensemble.py:156` `[code]`) | `pope5` or `wu47` ($M=5$ members) | `175,095` (`pope5`) / `188,535` (`wu47`) | Static $O(3)$ (`pope5`); $SO(3)$ (`wu47`) `[code]` | Default `"none"` (propagated to members; supports `"project"`, `"hard_spectral"`) `[code]` | TorchScript + JSON ABI v1.1 (`scripts/openfoam/export_tbnn_openfoam.py:188-211` `[code]`) |
| `implicit_rans_tbnn` | `ImplicitRansTBNN` (`src/models/turbulence/gen5_implicit_rans.py:10` `[code]`) | `pope5` or `wu47` | `34,954` (`pope5`) / `37,642` (`wu47`) | Static $O(3)$ (`pope5`); $SO(3)$ (`wu47`) `[code]` | Default `"hard_spectral"` ($C^\infty$ `soft_lumley_realizable_map`, `src/models/turbulence/gen5_implicit_rans.py:21-25` `[code]`) | Shares `ResidualTBNN` `state_dict` for TorchScript + JSON export; note `OpenFOAMTBNNWrapper` applies `project_realizable` rather than `soft_lumley_realizable_map` (`scripts/openfoam/export_tbnn_openfoam.py:118-119` `[code]`); external Rust/C++ `"hard_spectral"` parity `[unverified]` |
| `sparta_closure` | `SpaRTAClosure` (`src/models/turbulence/sparta2020.py:217` `[code]`) | `pope5` (compact $(I_1, I_2)$ or full Pope-5 polynomial library) | `0` trainable NN weights (`6`–`24` sparse symbolic coefficients + `4`–`6` $R_k$ coefficients `[code]`) | Static $O(3)$ (`pope5`) `[code]` | Default `"none"` (supports `"project"`, `"hard_spectral"`) `[code]` | Compact JSON ABI v1.1 (`sparta_closure`) + standalone C++17 header (`export_sparta_json`, `export_cpp_header`); native OpenFOAM C++17 support + implicit $R_k$ injection verified in `cfd-openfoam-tbnn` |

*Note:* Individual YAML presets can override depth/width (e.g., `num_blocks: 3` in older duct configs yields fewer parameters than the `num_blocks=4` class default above). None of the registered closures satisfy full time-dependent material objectivity ($Q(t)$) because the mean rotation-rate tensor $R$ transforms non-objectively without a frame-rotation correction (`src/physics/turbulence/kinematics.py` `[code]`).

---

## Hardware Telemetry & Memory Profiling

Every `train_tbnn` and `train_pinn` run automatically writes `hardware_telemetry.json` into its run directory (`outputs/runs/<experiment>_<timestamp>/`) using [`src/utils/telemetry.py`](../src/utils/telemetry.py) (zero mandatory external dependencies beyond stdlib + `torch.cuda`, with optional `psutil` RSS support and native Win32/`/proc` fallbacks).

### 1. Schema of `hardware_telemetry.json`

| Field | Type | Description |
| :--- | :--- | :--- |
| `device`, `dtype`, `gpu_name`, `cuda_version` | `str \| null` | Active execution device, tensor precision, and CUDA GPU metadata. |
| `wall_time_s`, `epochs_recorded`, `ms_per_epoch` | `float \| int \| null` | Total run wall-clock duration and average training milliseconds per epoch. |
| `peak_vram_mb`, `reserved_vram_mb` | `float` | CUDA `max_memory_allocated` and `max_memory_reserved` in MiB (`0.0` on CPU). |
| `end_vram_allocated_mb`, `end_vram_reserved_mb` | `float` | Residual CUDA memory at exit (before final cache flush). |
| `peak_cpu_alloc_mb` | `float` | Peak Python heap allocation recorded by `tracemalloc` (MiB). |
| `cpu_rss_start_mb`, `cpu_rss_end_mb`, `cpu_rss_delta_mb` | `float \| null` | Process Resident Set Size (MiB) at start, end, and net delta. |
| `rss_slope_mb_per_epoch`, `cpu_rss_monotonic_growth` | `float \| bool` | OLS slope of epoch-boundary RSS and monotonic leak indicator (`true` only when RSS increases monotonically across `>= 4` epochs with slope `>= 0.5 MiB/epoch`). |
| `epoch_samples`, `stages` | `list`, `dict` | Optional per-epoch time series and stage breakdown (`training`, `evaluation`). |

### 2. Reproducing Per-Test Telemetry via `pytest --telemetry`

The `--telemetry` pytest CLI flag is disabled by default so routine test runs stay fast and quiet. Enable it whenever profiling runtime, CPU RAM stability, or CUDA VRAM peaks:

```bash
# Unit telemetry tests (CPU + CUDA)
uv run pytest -v --telemetry tests/utils/test_telemetry.py

# End-to-end TBNN pipeline + CUDA VRAM budget guard + multi-epoch CPU stability guard
uv run pytest -v --telemetry tests/integration/test_tbnn_pipeline.py
```

At session end, pytest prints a consolidated `Hardware Telemetry Summary (--telemetry)` table listing `Time(s)`, `RSS Δ(MiB)`, `CPU Peak(MiB)`, `VRAM Peak(MiB)`, and `VRAM Res(MiB)` per test plus the session peak row.

### 3. Interpreting CPU RSS & CUDA VRAM Regressions

- **Autograd graph retention (CPU or GPU):** Look for `cpu_rss_monotonic_growth: true`, positive `rss_slope_mb_per_epoch` (`> 0.5 MiB/ep`), or rising `cpu_alloc_mb` across `epoch_samples`. Check for un-detached loss scalars (`loss.item()` / `loss.detach()`) or tensors appended to lists across epochs.
- **CUDA workspace blowups (`peak_vram_mb` spikes):** A jump in `test_tbnn_cuda_vram_budget` from `~27 MiB` toward `> 512 MiB` usually indicates an unintended call to cuSOLVER `torch.linalg.eigvalsh` on large batched 3×3 tensors instead of `anisotropy_eigenvalues_analytical`.
- **Cross-run CUDA leaks:** In sequential runs (`round_1` → `round_2`), `end_alloc` must return near `0.00 MiB` (`<= 16 MiB`) and `peak_alloc` must not climb monotonically (`<= 32 MiB` drift). Note that a single-test positive `RSS Δ` on the first CUDA test of a pytest session is normal one-time CUDA driver/context initialization overhead — always judge leaks from multi-epoch slopes (`rss_slope_mb_per_epoch`) or sequential round deltas.

---

## Quick Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `ValueError: dataset.val_reynolds must be non-empty` | Anti-leakage guard preventing test-set selection | Specify a held-out `val_reynolds` or `val_files` separate from `test_*`. |
| `[A Posteriori WARNING] Solver did NOT converge` | 2D stretched-mesh $96 \times 96$ solver hit `aposteriori_max_iter` before reaching `aposteriori_tol` | Increase `training.aposteriori_max_iter` (e.g. `12000` for real $96 \times 96$ duct DNS) or run full 3D RANS via `cfd-openfoam-tbnn`. |
| CUDA Out-Of-Memory on 4–6 GB GPUs | Large `batch_size` on `ensemble_tbnn` | Lower `training.batch_size` (e.g., `1024` → `512`) or run with `--device cpu`. |
| `float64` error on macOS MPS | Apple Metal backend does not support `float64` | Pass `--device cpu` when running `pytest` or `float64` configs. |
| `kaggle: command not found` | Kaggle CLI not installed in active `.venv` | Run `uv pip install kaggle` and verify `~/.kaggle/access_token`. |
