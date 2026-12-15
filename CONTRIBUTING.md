# Contributing to `cfd-torch-labs`

Thank you for your interest in contributing to **`cfd-torch-labs`**. This repository is maintained as a reproducible Scientific Machine Learning (SciML) research laboratory for Computational Fluid Dynamics (CFD), combining 2D Navier–Stokes PINNs and 3D $O(3)$/$SO(3)$-equivariant Tensor Basis Neural Network (TBNN) turbulence closures.

All contributions—bug fixes, new turbulence closures, solver improvements, documentation, and benchmark suites—must uphold the engineering, reproducibility, and physical-verification standards below.

---

## 1. Local Environment Setup (`uv`)

`cfd-torch-labs` uses [`uv`](https://docs.astral.sh/uv/) (Python 3.11 or 3.12) and `uv.lock` for deterministic dependency management.

```bash
# Lightweight clone (recommended)
git clone --filter=blob:none https://github.com/will-theodoro/cfd-torch-labs.git
cd cfd-torch-labs

# Create .venv and install runtime + dev (pytest, ruff) dependencies
uv sync --group dev

# Verify CLI and registered closures/methods
uv run python run.py --list-methods
```

**Hardware & Precision Notes:**
- **CUDA GPUs (Windows/Linux):** Supported for both `float32` training and `float64` verification (`--device auto`).
- **CPU (Linux/Windows/macOS):** Supported everywhere (`--device cpu`) with full `float64` verification.
- **Apple Silicon (MPS):** Supported for `float32` training; run `float64` verification gates on `--device cpu`.

---

## 2. Git Branch Workflow & Repository Hygiene

- **Protected Branches:** Both `main` and `develop` are protected. **Never** commit directly to `develop` or `main`.
- **Feature Workflow (`feature/* -> develop -> main`):**
  1. Branch off `develop` using a descriptive prefix: `feature/<topic>`, `fix/<topic>`, `refactor/<topic>`, `docs/<topic>`, or `chore/<topic>`.
  2. Keep commits focused and atomic, with technical English messages (e.g., `feat(models): ...`, `fix(physics): ...`, `docs(protocol): ...`).
  3. Open a Pull Request targeting **`develop`** and verify all GitHub Actions CI checks (`lint-and-test`) pass green. Maintainers merge `develop` into `main` for releases.
- **Isolated `gh-pages` Policy:** Static HTML builds, KaTeX web fonts, and rendered PNG figures live **exclusively** on the `gh-pages` branch (deployed via `.github/workflows/docs.yml`). Do **not** commit generated `docs/**/*.html`, KaTeX fonts, or PNG figures into `develop` or `main`.
- **No Heavy or Private Artifacts:** Never commit datasets (`data/raw/`, `data/processed/`), model checkpoints (`*.pt`, `*.pth`, `*.npz`, `*.h5`), visualization outputs (`outputs/`, `*.vtk`, `*.vtu`), credentials, or local machine paths.

---

## 3. Mandatory Requirements for New Turbulence Closures

To add a new RANS Reynolds-stress anisotropy closure (`b_ij`) to Track 2:

1. **Class Interface & Registry:**
   - Implement your model in `src/models/turbulence/<your_model>.py` inheriting from `BaseTBNN` (`src/models/turbulence/base.py`).
   - Register it with `@MODEL_REGISTRY.register("<your_model_key>")` (`src/core/registry.py`) and re-export it in `src/models/turbulence/__init__.py`.
   - Support `realizability_mode: Literal["none", "project", "hard_spectral"]` consistently with `BaseTBNN`.
2. **Historical Fidelity (*Baseline Exception*):**
   - Do **not** modify the original architecture, invariant set, pure-MSE loss, or default `realizability_mode="none"` of historical baselines (`Gen 0` `BoussinesqBaseline` and `Gen 1` `LingTBNN`).
3. **Tensor Conventions & Numerical Hygiene:**
   - Strictly follow `grad_u[..., i, j] = dU_i / dx_j` (use `from_openfoam_grad` for OpenFOAM `fvc::grad(U)` transpose conversion).
   - Remove residual trace from strain rate $S$ (`enforce_traceless_s=True`), use Frobenius/spectral `max_norm` scaling only (never elementwise clipping), and sanitize near-zero invariant standard deviations (`sanitize_standardize_std`, `std <= 1e-6 -> 1.0`) to prevent roundoff amplification on degenerate shear/duct invariants ($\lambda_3 = \lambda_4 = 0$).
4. **Mandatory `float64` & `float32` Verification Tests:**
   - Add tests under `tests/models/` or `tests/physics/` verifying:
     - **Symmetry & tracelessness:** $\|b - b^T\|_\infty < 10^{-12}$ and $|\operatorname{tr}(b)| < 10^{-12}$ in `float64`.
     - **Equivariance:** Static $O(3)$ ($\det Q = \pm 1$, Haar/Mezzadri random orthogonal matrices) for Pope-5 closures, or exact $SO(3)$ ($\det Q = +1$) for Wu-47 closures, with `< 1e-11` error in `float64` and verified in `float32` (including degenerate pure-shear states).
     - **Lumley realizability & gradient safety:** Report raw vs. post-projection violation rates separately; if using `realizability_mode="hard_spectral"`, verify `0%` violations under extreme inputs ($\|b\|_F \sim 10^3$) and finite `gradcheck` gradients at degenerate 1C/2C/3C states.
   - **Zero tolerance-relaxation policy:** Never loosen an assertion threshold to make a failing physics test pass; diagnose and fix the numerical root cause.
5. **Anti-Leakage Splits & *A Posteriori* Coupling Labels:**
   - Split datasets strictly by physical case (**leave-Re-out** or **leave-geometry-out**), never randomly across correlated CFD cells.
   - Declare one of the three canonical coupling labels (`frozen-RANS`, `semi-coupled`, or `full-coupled-RANS`) on every *a posteriori* metric, table, and config.
6. **Documentation Sync (CI-Enforced):**
   - Add your model to the **Registered Models Summary** table in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) (automatically verified by `tests/docs/test_cards_consistency.py`).

---

## 4. Pre-PR Verification Checklist

Run the following checks before opening a Pull Request:

```bash
# 1. Lint & formatting check (Ruff)
uv run ruff check .

# 2. Full verification, physics, solver, docs-consistency & integration test suite
uv run pytest -v

# 3. Optional: CPU RAM / CUDA VRAM hardware telemetry & leak guard profiling
uv run pytest -v --telemetry tests/integration/test_tbnn_pipeline.py
```

When modifying `src/models/` or `src/pipelines/`, include the observed CUDA `peak_vram_mb` (`max_memory_allocated`) and `reserved_vram_mb` (`max_memory_reserved`) from `--telemetry` in your PR description if you have a CUDA GPU available.

---

## 5. Reporting Bugs & Proposing Benchmarks

- **Bug Reports:** Open a GitHub Issue including your OS, Python/PyTorch versions, execution device (`cpu`/`cuda`/`mps`), exact command or Hydra config, and minimal reproduction steps. For numerical/physics discrepancies, include `float64` error magnitudes and input tensor diagnostics.
- **New Benchmarks & Protocol Amendments:** Benchmark proposals must document dataset provenance, licenses, and physical splits following [`docs/DATA_CARD.md`](docs/DATA_CARD.md) and adhere to the statistical power and temporal-honesty rules in [`docs/PROTOCOL.md`](docs/PROTOCOL.md) (minimum $n \ge 6$ paired seeds for $\alpha = 0.05$, $n = 10$ for confirmatory studies).
