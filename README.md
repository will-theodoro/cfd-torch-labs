# CFD Torch Labs

[![CI](https://github.com/will-theodoro/cfd-torch-labs/actions/workflows/ci.yml/badge.svg)](https://github.com/will-theodoro/cfd-torch-labs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](pyproject.toml)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](pyproject.toml)
[![Docs: Interactive KaTeX](https://img.shields.io/badge/Docs-Interactive%20Mindmaps-0ea5e9.svg)](https://will-theodoro.github.io/cfd-torch-labs/)
[![Notebooks: Jupyter / Colab](https://img.shields.io/badge/Notebooks-9%20Interactive%20Labs-F37626.svg?logo=jupyter)](notebooks/README.md)

**$SO(3)$-equivariant TBNN turbulence closures** (Ling 2016 → Wu 2018/2019 + split-conformal UQ) and 2D Navier–Stokes **PINNs** (`1.07%` rel. $L_2$ vs. Ghia 1982) in PyTorch (CUDA / Apple MPS / CPU), backed by automated `float64` numerical verification.
Trains and verifies realizable Reynolds-stress models in Python, then deploys zero-LibTorch JSON/C-ABI weights along an end-to-end **`PyTorch → Rust/C-ABI → OpenFOAM-11`** bridge for coupled RANS simulation.

<p align="center">
  <img src="https://will-theodoro.github.io/cfd-torch-labs/assets/figures/tbnn_aposteriori_secondary_flow.png" alt="Real McConkey/Pinelli 96x96 stretched-mesh square-duct Re=2000 secondary flow: Real DNS u_ref, DNS-b_ref Driven, Linear Boussinesq, and Wu (2018) 47-invariant Deep Ensemble TBNN" width="100%">
  <br>
  <em><b>Unseen McConkey/Pinelli square-duct DNS (Re = 2000, 96×96 stretched mesh):</b> (1) real DNS <code>u_ref</code> (peak 0.0098), (2) 2D solver w/ DNS <code>b_ref, k_ref</code> (<code>9.29%</code> rel-L2, <code>r = 0.9986</code>), (3) linear Boussinesq / k-ω SST (<code>100%</code> rel-L2, <code>V = W = 0</code>), and (4) Wu-47 Deep Ensemble TBNN w/ RANS <code>k</code>.<br>
  <b>Key finding:</b> TBNN recovers all 8 Prandtl corner vortices at <code>66.9%</code> rel-L2 (<code>r = 0.8456</code>, ~45% peak overshoot from RANS <code>k</code> discrepancy) vs. <code>100%</code> rel-L2 for linear Boussinesq.</em>
</p>

---

## 2-Command Quickstart

Works on **Windows**, **Linux**, and **macOS** via [uv](https://docs.astral.sh/uv/) or standard `pip install -e .` (for an ultra-fast lightweight clone without historical blobs, use `git clone --filter=blob:none https://github.com/will-theodoro/cfd-torch-labs.git`):

```bash
uv sync --group dev                    # Or: pip install -e .
uv run python run.py --method tbnn --config configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_synthetic.yaml
```

📖 **Full step-by-step guide by scenario:** **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)** · 📓 **Interactive Jupyter / Google Colab labs (9 notebooks):** **[`notebooks/README.md`](notebooks/README.md)**.

<details>
<summary><b>More commands: Hydra overrides, cross-generation benchmark suites, Cavity PINN &amp; pytest telemetry</b></summary>

```bash
uv run python run.py --method tbnn dataset=duct_synthetic features=wu2018_wu47 model=wu2019_optimal_nut training.epochs=60
uv run python scripts/run_benchmark_suite.py --suite configs/turbulence/suites/leave_re_out_duct_synthetic.yaml
uv run python run.py --method pinn --config configs/pinn/cavity_re100_primitive.yaml  # Adam + L-BFGS + Ghia (1982) V&V
uv run pytest -v                                                                     # Full pytest suite (CPU CI + CUDA telemetry/VRAM guards): float64 MMS/GCI, O(3) Haar, hard Lumley, Wu-2019, conformal UQ, docs & notebooks
uv run pytest -v --telemetry tests/integration/test_tbnn_pipeline.py                 # Optional per-test CPU/RAM & CUDA/VRAM telemetry summary table
```

</details>

---

## The Ecosystem

End-to-end decoupled architecture (**`PyTorch → JSON ABI v1.1 / TorchScript → Rust C-ABI → OpenFOAM-11`**) keeping heavy native toolchains out of the Python research lab while sharing strict `float64`-verified contracts:

| Repository | Pipeline Stage | Core Scope & Interface Contract |
| :--- | :--- | :--- |
| **[`cfd-torch-labs`](https://github.com/will-theodoro/cfd-torch-labs)** *(this repo)* | **Training, SpaRTA & `float64` V&V** | PyTorch PINNs, $SO(3)$-equivariant TBNN closures (Gen 0 → Gen 5), Phase 2 **SpaRTA** sparse symbolic + $R_k$ discovery, Lumley realizability, 5-DoF split-conformal UQ, 2D differentiable duct solver, and `tbnn_weights.json` (ABI v1.1) / C++17 header export. |
| **[`cfd-kernels-rs`](https://github.com/will-theodoro/cfd-kernels-rs)** | **Rust / C-ABI Zero-LibTorch Inference** | Zero-alloc Rayon Rust (`PyO3`/`maturin` + C-ABI v1.1) kernels achieving `< 3.1e-15` `float64` parity vs. PyTorch and up to **`1.85×`** speedup over 20-thread C++17 OpenMP (`8.50 ms/iter` for `LingTBNN` on 14,751 cells). |
| **[`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn)** | **OpenFOAM-11 / v2606 C++17 Closures** | Dual-lineage OpenFOAM (`wmake`) `tbnnNonlinearSST` (with implicit $R_k$ & `sstOrthogonal`/`optimalNut` modes), `tbnnNonlinearKE`, native `sparta_closure` evaluator, and wall-resolved 3D `full-coupled-RANS` validation cases. |

---

## Interactive Documentation, Mindmaps & Notebooks (EN / PT-BR)

- 👉 **Bilingual Interactive Mindmaps & Derivations (offline KaTeX on GitHub Pages):** **[will-theodoro.github.io/cfd-torch-labs](https://will-theodoro.github.io/cfd-torch-labs/)**
- 📓 **9 Self-Contained Jupyter / Google Colab Notebooks ([`notebooks/README.md`](notebooks/README.md)):** Chronological walkthroughs across the PINN & TBNN evolution (thin wrappers over `src/` and Hydra `configs/`, with `MODE = "quick"` vs `"full"` and one-click Colab badges).

<details>
<summary><b>Browse all 5 Bilingual Mindmaps &amp; Conceptual Guides (EN / PT-BR)</b></summary>

- **Fluid Mechanics & RANS:** Navier–Stokes, Reynolds decomposition, wall units, anisotropy, and Prandtl's 2nd-kind secondary flow ([EN](https://will-theodoro.github.io/cfd-torch-labs/en/mindmaps/01-mecanica-dos-fluidos.html) · [PT-BR](https://will-theodoro.github.io/cfd-torch-labs/mindmaps/01-mecanica-dos-fluidos.html))
- **TBNN Architecture & Coupling:** Pope (1975) basis, Ling (2016) invariance, Lumley realizability, barycentric map ([EN](https://will-theodoro.github.io/cfd-torch-labs/en/mindmaps/02-tbnn.html) · [PT-BR](https://will-theodoro.github.io/cfd-torch-labs/mindmaps/02-tbnn.html))
- **Tensor Mathematics:** Index notation, Cayley–Hamilton reduction, $SO(3)$ equivariance ([EN](https://will-theodoro.github.io/cfd-torch-labs/en/mindmaps/03-matematica.html) · [PT-BR](https://will-theodoro.github.io/cfd-torch-labs/mindmaps/03-matematica.html))
- **Conceptual Guide 01:** Complete derivations from continuum mechanics to Reynolds-stress anisotropy ([EN](https://will-theodoro.github.io/cfd-torch-labs/en/conceitos/01-mecanica-dos-fluidos.html) · [PT-BR](https://will-theodoro.github.io/cfd-torch-labs/conceitos/01-mecanica-dos-fluidos.html))
- **Conceptual Guide 02:** TBNN Evolution — Pope (1975) → Wu (2018) 47 invariants, differentiable realizability, Deep Ensemble UQ & *a posteriori* duct RANS ([EN](https://will-theodoro.github.io/cfd-torch-labs/en/conceitos/02-tbnn-evolucao.html) · [PT-BR](https://will-theodoro.github.io/cfd-torch-labs/conceitos/02-tbnn-evolucao.html))

</details>

<details>
<summary><b>Browse all 9 Chronological Jupyter / Google Colab Notebooks (<code>notebooks/</code>)</b></summary>

1. [`01_pinn_cavity_kovasznay_ghia1982.ipynb`](notebooks/01_pinn_cavity_kovasznay_ghia1982.ipynb) — Kovasznay `float64` MMS verification + Lid-Driven Cavity PINN + Ghia (1982) validation.
2. [`02_pope_basis_so3_and_lumley_realizability.ipynb`](notebooks/02_pope_basis_so3_and_lumley_realizability.ipynb) — Pope (1975) basis, Wu (2018) 47-invariant rank/parity diagnostics, $SO(3)$ equivariance (`< 1e-11`), and Lumley barycentric triangle.
3. [`03_ling2016_tbnn_classic_square_duct.ipynb`](notebooks/03_ling2016_tbnn_classic_square_duct.ipynb) — **Gen 0 → Gen 1 (Ling, Kurzawski & Templeton 2016):** faithful 8×30 `LeakyReLU` Pope-5 `LingTBNN` vs linear Boussinesq on square duct, live `float64` $SO(3)$ rotation check on trained weights, learned $g^{(1\dots 10)}$, Lumley realizability gap, and *a posteriori* corner vortices.
4. [`04_square_duct_dns_aposteriori_and_uq.ipynb`](notebooks/04_square_duct_dns_aposteriori_and_uq.ipynb) — **Gen 2 (Wu 2018 + UQ):** real McConkey/Pinelli $96\times 96$ stretched-mesh DNS (auto-fallback to synthetic), *a posteriori* secondary-flow RANS solver vs DNS `u_ref`, and 5-DoF UQ reliability diagrams.
5. [`05_multigeometry_lgo_and_wu2019_optimal_nut.ipynb`](notebooks/05_multigeometry_lgo_and_wu2019_optimal_nut.ipynb) — **Phase 1 (Leave-Geometry-Out + Wu 2019 $\nu_t^*$):** controlled Gen 1 → Gen 2 ablation on unseen `periodic_hills` and Wu (2019) conditioning diagnostics.
6. [`06_openfoam_and_rust_deployment_bridge.ipynb`](notebooks/06_openfoam_and_rust_deployment_bridge.ipynb) — **Deployment Bridge:** OpenFOAM ASCII I/O (`from_openfoam_grad`), JSON ABI v1.1 & TorchScript export, and `float64` parity verification.
7. [`07_aposteriori_rans_solver_and_stability.ipynb`](notebooks/07_aposteriori_rans_solver_and_stability.ipynb) — **Solver V&V & Stability:** full stretched-mesh `float64` MMS (order `2.00` + Roache GCI), uniform-solver implicit/explicit split invariance, conservative $g^{(1)}>0$ splitting (`< 1e-14`), and *a priori* → *a posteriori* error amplification.
8. [`08_custom_closure_and_hydra_benchmark_guide.ipynb`](notebooks/08_custom_closure_and_hydra_benchmark_guide.ipynb) — **Researcher Guide:** implement & register a custom closure (`MODEL_REGISTRY`), pass the `float64` $SO(3)$ gate, and run multi-seed Hydra suites.
9. [`09_pinn_streamfunction_and_cavity_re400.ipynb`](notebooks/09_pinn_streamfunction_and_cavity_re400.ipynb) — **Track 1 Advanced (PINNs):** `primitive` vs exact divergence-free `streamfunction` ($\nabla \cdot \mathbf{u} \equiv 0$) and $Re = 400$ Fourier-MLP cavity.

</details>

---

## Benchmark Results & Numerical Verification

- **Automated CI (`ubuntu-latest`, CPU):** Runs the full CPU-compatible `pytest` suite (all suites except the CUDA-only telemetry/VRAM leak guards, which run automatically on CUDA GPUs; run `uv run pytest --collect-only -q` for the live test count) verifying `float64` MMS/GCI, static $O(3)$ / $SO(3)$ equivariance (`< 1e-11`), $C^\infty$ hard Lumley realizability, Wu-2019 orthogonality, 5-DoF split-conformal UQ, scientific card consistency, telemetry, and zero-download notebook execution.
- **Local GPU Measurements (`NVIDIA RTX 3050`, CUDA):** The real McConkey et al. (2021/2024) DNS/LES and Ghia (1982) PINN tables below were measured locally on an RTX 3050 GPU because GitHub Actions CI runs CPU-only without Kaggle dataset credentials. See [Limitations & Threats to Validity](#limitations--threats-to-validity) below.

<details>
<summary><b>Full Automated CI Verification Scope (CPU CI + CUDA Telemetry/VRAM Guards)</b></summary>

- **Automated CI (`ubuntu-latest`, CPU):** Executes all CPU-compatible suites across `tests/physics/`, `tests/models/`, `tests/solvers/`, `tests/utils/`, `tests/docs/`, and `tests/integration/` (with CUDA-only telemetry/VRAM leak guards running automatically on CUDA GPUs), verifying `float64` Kovasznay MMS (`< 1e-11`), static $O(3)$ equivariance ($\det Q = \pm 1$, Haar/Mezzadri sampling), $SO(3)$ invariance across all 47 Wu invariants (`< 1e-11`, functional Jacobian rank 11, 27/20 $O(3)$ reflection parity), Pope-10 pointwise rank 5, closed-form 3×3 symmetric eigensolver parity + `gradcheck` + degenerate 1C/2C/3C gradients, $C^\infty$ hard spectral Lumley realizability (`0%` violations at $\|b\|_F \sim 10^3$), degenerate invariant std sanitization, Wu-2019 optimal $\nu_t^*$ orthogonality (`< 1e-12`), conservative $g^{(1)} > 0$ implicit/explicit splitting, uniform-solver split invariance (`exact_variable_viscosity_curl_2d`, 39× error reduction), full stretched-mesh solver MMS (`n = 33, 65, 129`, ~7:1 `tanh` stretch, order `2.00`, Roache GCI `0.047%`), MPS CPU-`float64` fallback, 5-DoF split-conformal UQ calibration, paired multi-seed statistics, CPU/CUDA hardware telemetry, scientific protocol/data/model card consistency, Hydra composition, and zero-download notebook execution.

</details>

### Track 1 — 2D Laminar Lid-Driven Cavity PINN ($Re = 100$)

Two-stage optimization (**Adam + CosineAnnealingLR → L-BFGS `strong_wolfe`**) with Sobol collocation points, Wang et al. (2021) Modified MLP, and both `primitive` $(u, v, p)$ and exact divergence-free `streamfunction` $(\psi, p)$ formulations.

| Metric | PINN (`configs/pinn/cavity_re100_primitive.yaml`) | Ghia et al. (1982) | Error |
| :--- | :---: | :---: | :---: |
| Centerline $u(0.5, y)$ | — | Table I (17 stations) | **1.07% rel. $L_2$** (MAE `0.0037`) |
| Centerline $v(x, 0.5)$ | — | Table II (17 stations) | **2.96% rel. $L_2$** (MAE `0.0031`) |
| Primary vortex $(x_c, y_c)$ | `(0.6142, 0.7402)` | `(0.6172, 0.7344)` | `0.0065` Euclidean |
| Primary vortex $\psi_{\min}$ | `-0.10030` | `-0.10342` | `3.0%` |
| Interior PDE residual (RMS) | `0.0248` (`median 0.0146`) | `0` | — |

<details>
<summary><b>View Track 1 Visual Validation (Ghia 1982 Centerlines &amp; 2×2 CFD Dashboard)</b></summary>
<p align="center">
  <img src="https://will-theodoro.github.io/cfd-torch-labs/assets/figures/pinn_ghia1982_validation.png" alt="Ghia et al. 1982 centerline velocity validation" width="96%">
</p>
<p align="center">
  <img src="https://will-theodoro.github.io/cfd-torch-labs/assets/figures/pinn_cavity_dashboard.png" alt="2x2 CFD diagnostic dashboard: streamlines, pressure, vorticity, PDE residual" width="92%">
</p>
</details>

### Track 2 — 3D RANS Turbulence Closure & TBNN Evolution (Real McConkey 2021 DNS)

#### A) Real Physical DNS Benchmark — McConkey, Yee & Lien (2021) Square Duct (`komegasst` → Pinelli 2010 DNS)

Strict leave-$Re$-out generalization split over the real Kaggle DNS dataset (`ryleymcconkey/ml-turbulence-dataset`, 96×96 wall-stretched cross-section, 9,216 cells per case):
- **Train:** $Re \in \{1100, 1500, 1800, 2600, 3500\}$ (`46,080` cells) · **Val:** $Re = 2900$ (`9,216` cells) · **Unseen Test:** $Re = 2000$ (`9,216` cells)

| Model (Real McConkey DNS, Unseen $Re = 2000$) | Invariants & Physics Regularization | Test Frob. RMSE | Reduction vs. Exact Boussinesq | $b_{22}-b_{33}$ $R^2$ | Post-Proj Unrealizable | UQ 95% Cov. (5-DoF) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Exact Linear Boussinesq** | $b = -C_\mu (k/\varepsilon) S$ ($C_\mu = 0.09$) | `0.6320` | — | `0.000` | `0.00%` | — |
| **`LingTBNN` (2016)** (`ling2016_mcconkey_duct.yaml`) | Pope 5 inv (`ling2016`), 8×30 Tanh | `0.2581` | **59.2%** | `0.6255` | `0.00%` | — |
| **`DeepEnsembleTBNN` (Wu 47 + Bootstrapped UQ)** (`wu2018_47inv_ensemble_uq_mcconkey_duct.yaml`) | **Wu 47 inv** (`wu2018`) + M=5 $\beta$-NLL + $\mathcal{L}_{\text{real}}$ | **`0.2103`** | **66.7%** (`66.7%` vs SST `nut_rans`) | **`0.6655`** | **`0.00%`** | **`76.6%/93.9%`** (`ECE=0.054`) |

- **Real stretched-mesh *a posteriori* validation directly against Pinelli (2010) / McConkey (2021) DNS `u_ref` ($96\times 96$, 8.15:1 wall stretching, unseen $Re = 2000$):**
  - **Solver validation (DNS `b_ref` + DNS `k_ref`):** reproduces the real 3D DNS secondary velocity field `u_ref` to **`9.29%` rel-$L_2$** (`5.71%` at `max_iter=4000`, `r = 0.9989`) and **`r = 0.9986`** correlation (peak $|V_{\text{sec}}| = 0.0091$–`0.0095` vs `0.0098` DNS).
  - **Linear Boussinesq / $k$-$\omega$ SST:** `100.0%` rel-$L_2$ ($V = W = 0$, misses all 8 Prandtl corner vortices).
  - **Bootstrapped `DeepEnsembleTBNN` (using RANS $k$):** exploratory hero run recovers all 8 Prandtl corner vortices with **`r = 0.8456`** and **`66.92%` rel-$L_2$** (peak `0.0142` vs `0.0098` DNS, ~45% peak overshoot, residual core artifacts). Across **10 confirmatory seeds (`protocol-v1.1`, `[1001..1010]`, `deterministic=true`)**, `DeepEnsembleTBNN` achieves *a priori* RMSE **`0.2109 ± 0.0007`** (`+66.6%` vs Boussinesq, $R^2(b_{22}-b_{33}) = 0.6659 \pm 0.0024$) and *a posteriori* **`rel_L2 = 73.88% ± 1.61%`** (`p_holm = 0.0332` vs `< 0.75`; `p = 0.0020`, `10/10` vs Boussinesq `100%`) with **`r = 0.8384 ± 0.0087`** (`10/10` > `0.80`), with `0/10` strict convergence at `max_iter=4000` (PDE residuals `3.19e-4`–`7.79e-4`); substituting exact `k_DNS` without smoothing `b_pred` worsens error (`76.43%`, `r = 0.5192`) due to 2nd-derivative amplification of *a priori* $b_{ij}$ noise — see [`docs/CONFIRMATORY_REPORT_v1_1.md`](docs/CONFIRMATORY_REPORT_v1_1.md).

#### B) Real Multi-Geometry **Leave-Geometry-Out** Confirmatory Benchmark (`protocol-v1.1`, 10 Disjoint Seeds + Holm–Bonferroni + TOST + Weighted Conformal UQ) — Unseen Separated `periodic_hills`

Pre-registered confirmatory cross-geometry generalization split (`configs/turbulence/suites/leave_geometry_out_mcconkey_hills.yaml`, **10 strictly disjoint seeds** `[1001..1010]`, `deterministic=true`, *a priori* frozen $k$-$\omega$ SST inputs, inverse-geometry-frequency balancing across 4 distinct flow families, evaluated against **both** exact $C_\mu$ Boussinesq and the actual $k$-$\omega$ SST `nut_rans` field with 95% Student-$t$ CIs, exact paired sign-flip permutation tests with $p_{\min} = 2/2^{10} = 0.00195$, Holm–Bonferroni FWER control, and paired TOST — full report in [`docs/CONFIRMATORY_REPORT_v1_1.md`](docs/CONFIRMATORY_REPORT_v1_1.md)):
- **Train (`470,220` cells):** `square_duct` + `parametric_bumps` + `converging_diverging_channel` + `curved_backward_facing_step`
- **Val (`264,908` cells):** held-out cases from training families (also used for split-conformal calibration — zero test leakage) · **100% Unseen Test (`73,755` cells):** all 5 `periodic_hills` steepness cases ($\alpha = 0.5 \dots 1.5$, massive separation & reattachment)

| Model (Generation / Ablation, `n = 10` Confirmatory Seeds) | Test Frob. RMSE ↓ (`mean ± std [95% CI]`) | Paired $p$ vs Gen 1a | vs. Exact Boussinesq | vs. Real SST `nut_rans` | $b^{\text{opt}}$ RMSE ↓ ($\nu_t^*$) | $b^{\perp}$ RMSE ↓ | UQ 68/95% Cov. (ECE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exact Linear Boussinesq** ($C_\mu = 0.09$) | `0.2770` | — | — | — | — | — | — |
| **Real $k$-$\omega$ SST Baseline** (`nut_rans`) | `0.2756` | — | `+0.5%` | — | — | — | — |
| **Gen 1a — `LingTBNN` (2016, LeakyReLU, Pope-5, 7.0k)** | `0.2265 ± 0.0029 [±0.0020]` | ref | `+18.2% ± 1.0%` | `+17.8% ± 1.0%` | `0.1074 ± 0.0234` | `0.2369 ± 0.0105` | — |
| **Gen 1b — `LingTBNN` (Ablation: Wu-47, 8.3k)** | `0.2072 ± 0.0040 [±0.0029]` | **`0.0020` (10/10)** | `+25.2% ± 1.5%` | `+24.8% ± 1.5%` | `0.0698 ± 0.0037` | `0.2021 ± 0.0050` | — |
| **Gen 2a — `ResidualTBNN` (Wu-2018, 47-inv, 37.6k)** | `0.2156 ± 0.0073 [±0.0052]` | `0.0039` (9/10) | `+22.2% ± 2.6%` | `+21.8% ± 2.7%` | `0.0742 ± 0.0065` | `0.2130 ± 0.0064` | — |
| **Gen 2b — `Wu2019OptimalNutTBNN` ($\nu_t^*$ + ortho $b^\perp$, 37.6k)** | `0.2168 ± 0.0063 [±0.0045]` | `0.0078` (9/10) | `+21.7% ± 2.3%` | `+21.3% ± 2.3%` | `0.0589 ± 0.0018` | `0.2083 ± 0.0063` | — |
| **Gen 2c — `DeepEnsembleTBNN` (Wu-47 + Bootstrapped + Weighted Conformal UQ)** | **`0.1983 ± 0.0017 [±0.0012]`** | **`0.0020` (10/10)** | **`+28.4% ± 0.6%`** | **`+28.0% ± 0.6%`** | **`0.0587 ± 0.0020`** | **`0.1932 ± 0.0020`** | Raw `68.1%/83.3%` (`0.079`)<br>Unw `97.0%` · **W-Conf `94.2%`** (`MPIW=0.318`) |

- **Confirmatory scientific takeaways (`protocol-v1.1`, `n = 10` disjoint seeds, `0` excluded seeds; full Holm–Bonferroni & TOST report in [`docs/CONFIRMATORY_REPORT_v1_1.md`](docs/CONFIRMATORY_REPORT_v1_1.md)):**
  1. **H1 CONFIRMED — Feature representation dominates cross-geometry transfer:** Upgrading `LingTBNN` (`LeakyReLU`, 8.3k) from Pope-5 to **Wu-47** invariants lowers OOD RMSE by $\bar{\Delta} = -0.0194 \pm 0.0050$ (`0.2265` → `0.2072`, Cohen's $d_z = -3.91$, **10/10 seeds**, $p_{\text{Holm}} = 0.0059$, nearly 2× larger than $\delta_{\min} = 0.010$ on both pooled and per-case macro-averages).
  2. **H2 NOT EQUIVALENT (honest negative TOST outcome):** Single-network `ResidualTBNN` (`37.6k`) degrades OOD RMSE vs. compact `LingTBNN (Wu-47)` (`8.3k`) by $\bar{\Delta} = +0.0084 \pm 0.0059$ (`9/10` seeds worse, 90% TOST CI `[+0.0050, +0.0119]` outside `±0.010`, $p_{\text{TOST}} = 0.2139$), confirming larger single MLPs overfit training geometries under severe shift.
  3. **H3a & H3b CONFIRMED — Bootstrapped Deep Ensemble + Weighted Conformal UQ wins on both accuracy and OOD calibration:** Across 10 disjoint seeds, `DeepEnsembleTBNN` beats every single-model closure on **10/10 seeds** and **5/5 hill steepness cases** (`0.1983 ± 0.0017` vs `0.2072 ± 0.0040`, $\bar{\Delta} = -0.0088$, $d_z = -2.16$, non-inferiority $p_{\text{Holm}} = 0.0039$) with a **~2.4× narrower 95% CI**. Under severe OOD shift, Tibshirani density-ratio weighted 5-DoF conformal calibration moves 95% coverage from over-conservative `97.02%` (unweighted) to **`94.23% ± 0.25%`** (`|cov - 0.95|` reduced 2.6× on **10/10 seeds**, $d_z = -3.50$, $p_{\text{Holm}} = 0.0059$, finite `MPIW = 0.3180`).
  4. **H5 (exploratory) & Real SST baseline:** Both linear baselines score nearly identically (`0.2756` vs `0.2770`; `DeepEnsembleTBNN` improves over actual SST `nut_rans` by **`+28.0% ± 0.6%`**). `Wu2019OptimalNutTBNN` enforces $\nu_t^{\text{eff}} \ge 0$ and $\langle b^\perp, S \rangle_F < 10^{-12}$ by construction and improves $b^{\text{opt}}$ RMSE to `0.0589 ± 0.0018` vs `0.0742 ± 0.0065` for `ResidualTBNN` (`10/10` seeds, noting direct `lambda_nut_star` supervision).

<details>
<summary><b>C) Zero-Download Synthetic Pipeline Verification &amp; Mathematical Properties</b></summary>

> [!NOTE]
> The built-in synthetic configs under `configs/turbulence/` (`*_synthetic.yaml`) evaluate on a controlled synthetic constitutive law (`generate_synthetic_square_duct_case`) strictly for **fast, zero-download pipeline verification** (training, realizability, UQ calibration, and 2D DST-I solver coupling). Because the synthetic target lies in the Pope tensor family and its fabricated velocity gradient `grad_u` is **not** a solution of the 2D RANS momentum PDE, synthetic runs verify code/constitutive recovery rather than physical turbulence modeling; use the real McConkey DNS/LES benchmarks above for scientific claims. With `exact_variable_viscosity_curl_2d` enabled in the uniform solver (`Re = 2000`, `48×48`), one-way secondary-flow verification reaches `9.57%` rel-$L_2$ (`res = 1.24e-5`, vs `100%` Boussinesq), while under-relaxed two-way coupling (`closure_relax = 0.25`) lowers the PDE residual 17× (to `5.33e-4`) and converges toward a different fixed point (`51.29%` vs the frozen 1-way reference) precisely because updating `grad_u` with the solver's $(V, W)$ departs from the inconsistent fabricated `grad_u_syn`. On the same run, 5-DoF split-conformal calibration (fitted strictly on `Val`) reduces synthetic UQ ECE by **20×** (`0.098` → `0.005`, coverage `81.6%/99.0%` → `68.2%/95.0%`).

- **Mathematical structure:**
  - The 10 Pope (1975) basis tensors span the 5D space of symmetric trace-free 3×3 tensors (pointwise rank 5); basis coefficients $g^{(n)}$ are regularized via `lambda_coeff_l2`.
  - The 47 Wu (2018) invariants form a minimal **polynomial integrity basis** with 11 functional degrees of freedom and exact $SO(3)$ invariance (27 even / 20 odd under improper reflections $O(3)\setminus SO(3)$ because $A_p, A_k$ are Levi-Civita pseudotensors).
  - The 2D duct secondary-flow solver uses Wu (2018) implicit/explicit coupling ($\nu_{\text{eff}} = \nu + \nu_t^{\text{eff}}$ implicit + only $b^{\perp}$ explicit, with exact $V=W=0$ for linear Boussinesq and two-way iterative closure re-evaluation on uniform grids; for stretched 3D meshes use [`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn)).

</details>

<details>
<summary><b>View Track 2 Visual Diagnostics (Real Stretched-Mesh DNS A Posteriori, 5-DoF Reliability Diagram &amp; Lumley Barycentric Map)</b></summary>
<p align="center">
  <img src="https://will-theodoro.github.io/cfd-torch-labs/assets/figures/tbnn_aposteriori_secondary_flow.png" alt="A posteriori stretched-mesh 96x96 McConkey Re=2000 square-duct secondary flow: Real DNS u_ref vs DNS-b_ref Driven vs Boussinesq vs TBNN" width="98%">
</p>
<p align="center">
  <img src="https://will-theodoro.github.io/cfd-torch-labs/assets/figures/tbnn_uq_reliability_diagram.png" alt="5-DoF predictive uncertainty reliability diagram and Expected Calibration Error (ECE)" width="46%">
  <img src="https://will-theodoro.github.io/cfd-torch-labs/assets/figures/tbnn_barycentric_map.png" alt="Lumley/Banerjee barycentric anisotropy triangle" width="46%">
</p>
</details>

### Phase 2 & 5 — Live 3D OpenFOAM `full-coupled-RANS` Validation (`SpaRTA + R_k` & Neural TBNNs)

Exported `protocol-v1.1` neural closures and Phase 2 **SpaRTA** sparse symbolic laws ([`src/models/turbulence/sparta2020.py`](src/models/turbulence/sparta2020.py), [`scripts/turbulence/discover_sparta_lgo.py`](scripts/turbulence/discover_sparta_lgo.py)) were verified to **`< 3.1e-15` `float64` 3-way parity** (`PyTorch ↔ C++17 ↔ Rust C-ABI`) and coupled live inside **OpenFOAM v2606** (`tbnnNonlinearSST`, `full-coupled-RANS`, `0.00%` realizability violations, $\max|\operatorname{tr}(b)| \le 10^{-8}$) in [`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn):

<p align="center">
  <img src="docs/figures/openfoam_3d_square_duct_validation.png" alt="OpenFOAM v2606 3D full-coupled-RANS square duct Re_b=2000 validation: DNS vs kOmegaSST vs DeepEnsembleTBNN vs SpaRTA+R_k" width="100%">
  <br>
  <em><b>3D <code>full-coupled-RANS</code> Square Duct (Re_b = 2000, 96×96 wall-resolved):</b> <code>SpaRTA + R_k</code> recovers all 8 Prandtl corner vortices (<code>r = +0.7973</code>, <code>VW rel-L2 = 0.6445</code>, <code>74.3%</code> DNS peak), reduces primary axial velocity error <code>U_x</code> by <b>-28.7%</b> (<code>0.1137 → 0.0811</code>), and breaks the ~40% SST TKE ceiling (<code>k rel-L2: 0.3862 → 0.3630</code>).</em>
</p>

<p align="center">
  <img src="docs/figures/openfoam_3d_periodic_hills_validation.png" alt="OpenFOAM v2606 full-coupled-RANS 100% unseen Periodic Hills Re_H=5600 validation: DNS vs kOmegaSST vs 6-term SpaRTA" width="100%">
  <br>
  <em><b>100% Unseen LGO <code>full-coupled-RANS</code> Periodic Hills (Re_H = 5600, 99×149 wall-resolved):</b> A 6-term symbolic SpaRTA law (zero periodic-hills training cells, <code>4.97 ms/iter</code>) slashes recirculation reattachment error by <b>-70.6%</b> (<code>x_r/H: 6.676 → 5.271</code> vs. DNS <code>4.684</code>).</em>
</p>

| Benchmark (`full-coupled-RANS`, OpenFOAM v2606) | Closure | Primary Flow Metric vs. DNS | Secondary / Separation Metric vs. DNS | $k$ rel-$L_2$ | Inference (14.7k cells) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Square Duct ($Re_b=2000$)** | `kOmegaSST` baseline | $U_x$ rel-$L_2$: `0.1137` | $(V,W)$ rel-$L_2$: `1.0000` ($r=0$) | `0.3862` | — |
| **Square Duct ($Re_b=2000$)** | `DeepEnsembleTBNN (Wu-47)` (`sstOrthogonal`) | $U_x$ rel-$L_2$: `0.0942` (-17.1%) | $(V,W)$ rel-$L_2$: `0.7862` ($r=+0.8065$) | `0.3860` | `115.8 ms` (Rust 20t) |
| **Square Duct ($Re_b=2000$)** | **`SpaRTA Symbolic + R_k`** (`injectRk=true`) | **$U_x$ rel-$L_2$: `0.0811` (-28.7%)** | **$(V,W)$ rel-$L_2$: `0.6445` ($r=+0.7973$)** | **`0.3630`** | **`4.97 ms`** (C++ 1t) |
| **Periodic Hills ($Re_H=5600$, 100% unseen)** | `kOmegaSST` baseline | $U_{xy}$ rel-$L_2$: `0.1350` | $x_r/H = 6.676$ (`+1.991H` vs. `4.684`) | `0.4411` | — |
| **Periodic Hills ($Re_H=5600$, 100% unseen)** | `LingTBNN (Pope-5)` (`sstOrthogonal`) | **$U_{xy}$ rel-$L_2$: `0.1258` (-6.8%)** | $x_r/H = 6.145$ (`+1.460H`, -26.7% err) | `0.4540` | **`8.50 ms`** (Rust 20t) |
| **Periodic Hills ($Re_H=5600$, 100% unseen)** | **`SpaRTA 6-Term Symbolic`** (`injectRk=false`) | $U_{xy}$ rel-$L_2$: `0.1318` (-2.4%) | **$x_r/H = 5.271$ (`+0.586H`, -70.6% err)** | `0.4576` | **`4.97 ms`** (C++ 1t) |

### Limitations & Threats to Validity

To keep scientific claims transparent and reproducible:
1. **2D Differentiable vs. Full 3D OpenFOAM Coupling:** Inside `cfd-torch-labs`, the PyTorch differentiable duct solver runs in `semi-coupled` mode (2D vorticity–streamfunction with frozen streamwise $U(y,z)$ and RANS $k(y,z)$). Full 3D `full-coupled-RANS` validation (solving coupled $U, p, k, \omega$ with nonlinear stress + implicit $R_k$) is now executed in [`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn) on both `squareDuct_Re2000_SST` and `periodicHills_Re5600_SST`; modifying the linear shear component (`optimalNut`/`sstDefect`) without a well-generalizing $R_k$ triggers TKE collapse due to the ~40% $k_{\text{SST}}$ deficit, whereas `sstOrthogonal` is unconditionally stable across both flows.
2. **A Priori vs. A Posteriori & OOD $R_k$ Gap:** Lower *a priori* $b_{ij}$ RMSE does not automatically guarantee lower *a posteriori* velocity error (on unseen `periodic_hills`, 6-term `SpaRTA` and `LingTBNN Pope-5` outperformed `DeepEnsembleTBNN Wu-47` in live 3D OpenFOAM). Likewise, pointwise algebraic $R_k$ broke the TKE ceiling in-family (`square_duct`, $R^2(r_k)=+0.258$) but extrapolated negatively on 100% unseen separated shear layers (`periodic_hills`, $R^2(r_k)<0$), motivating Phase 3 non-local Graph-TBNNs and Phase 4 FIML.
3. **Out-of-Distribution UQ Shift:** Split-conformal calibration guarantees nominal coverage only under exchangeability (`Val` and `Test` from the same distribution). Under severe cross-geometry shift (`periodic_hills` unseen), conformal calibration on training-family `Val` reduces undercoverage but does not eliminate domain-shift miscalibration.
4. **Hardware & CI Scope:** GitHub Actions CI executes the full CPU-compatible `pytest` suite (skipping only the CUDA-only telemetry/VRAM guards, which run automatically on CUDA GPUs; check `uv run pytest --collect-only -q` for the live count) on `ubuntu-latest` using zero-download fixtures and synthetic/MMS tests; real McConkey DNS/LES benchmarks require local Kaggle credentials (~850 MB CSVs) and were measured locally on CUDA (`float32` training, `float64` physics/solver checks). Cross-platform GPU differences (CUDA vs Apple MPS vs CPU) can shift single-seed PINN/TBNN runs by a few percent.
5. **Synthetic Constitutive Benchmarks:** Synthetic square-duct cases are strictly software/constitutive verification harnesses, not evidence of physical turbulence modeling generalization.

---

## Scientific Guarantees & Numerical Rigor

Every guarantee below is **implemented in `src/` and enforced by automated `pytest` suites** (no aspirational claims):

| Guarantee | Implemented Contract | Verification Gate |
| :--- | :--- | :--- |
| **Static $O(3)$ Equivariance** | Explicit distinction between **Galilean invariance** ($\mathbf{V}_0 = \text{const.}$), **static $O(3)$ equivariance** ($A^* = Q A Q^T$, $\det Q = \pm 1$), and **material objectivity** ($Q(t)$, where $R$ is non-objective without $\Omega^{\text{frame}}$). Tested with **Haar-measure (Mezzadri QR)** sampling. | `tests/physics/test_pope_basis.py`, `test_realizability.py`, `test_wu2018_and_uq.py` (`float64` `< 1e-11`, `float32` verified) |
| **Historical Fidelity (*Baseline Exception*)** | `Gen 0` (`BoussinesqBaseline`) and `Gen 1` (`LingTBNN`) preserve original architecture (`8×30` `LeakyReLU`), invariant set (`pope5`), pure-MSE loss ($\lambda_{\text{real}}=0$), and default `realizability_mode="none"`, while enforcing strict numerical hygiene without exceptions. | `tests/physics/test_realizability.py`, `tests/integration/test_tbnn_pipeline.py` |
| **Numerical Hygiene & Degenerate Invariants** | Explicit incompressible trace removal in $S$ (`enforce_traceless_s=True`), Frobenius-norm `max_norm` scaling only (elementwise clipping prohibited), and `sanitize_standardize_std` (`std <= 1e-6 -> 1.0`) preventing $10^6\times$ roundoff amplification on vanishing invariants ($\lambda_3=\lambda_4=0$) across training, coupled closures, and OpenFOAM/TorchScript/JSON export. | `tests/models/test_dataset.py`, `tests/integration/test_kaggle_and_openfoam.py`, `tests/physics/test_pope_basis.py` |
| **Well-Posed Pope Basis Diagnostics** | Avoids interpreting non-identifiable raw scalar coefficients $g^{(n)}$ across heterogeneous polynomial degrees ($1\dots 5$); evaluates weighted tensor contributions $\mathrm{RMS}(\|g^{(n)} T^{(n)}\|_F)$ and effective basis rank via SVD. | `tests/physics/test_pope_basis.py`, `notebooks/03_ling2016_tbnn_classic_square_duct.ipynb` |
| **Lumley Realizability & $C^\infty$ Regularity** | Reports **raw** vs. **post-projection** (`project_realizable`, $C^0$ at 1C/2C boundaries) violation rates separately, and provides `soft_lumley_realizable_map` (`realizability_mode="hard_spectral"`) for $C^\infty$ $O(3)$-equivariant hard realizability by construction (`0%` violations at $\|b\|_F \sim 10^3$, `gradcheck`-verified at 1C/2C/3C states). | `tests/physics/test_realizability.py` (`float32` + `float64`, `gradcheck`) |
| **Anti-Leakage & *A Posteriori* Coupling Labels** | Strictly physical splits (**leave-Re-out** / **leave-geometry-out**), train-only standardization statistics, and explicit canonical coupling labels (`frozen-RANS`, `semi-coupled`, `full-coupled-RANS`) on all *a posteriori* evaluations. | `tests/integration/test_audit_fixes.py`, `tests/solvers/test_aposteriori_solver.py` |

### Documentation for Scientific Use

- **[`docs/PROTOCOL.md`](docs/PROTOCOL.md)** — Confirmatory experimental protocol (`status: amended`, tag `protocol-v1.1`): temporal separation of exploratory vs. pre-registered confirmatory benchmarks, falsifiable hypotheses (H1–H5), primary metrics, Holm–Bonferroni / TOST statistics, and threats to validity.
- **[`docs/CONFIRMATORY_REPORT_v1_1.md`](docs/CONFIRMATORY_REPORT_v1_1.md)** — Complete 10-seed (`[1001..1010]`) confirmatory execution report for `protocol-v1.1` (H1–H5 verdicts, Holm–Bonferroni & TOST statistics, per-case `periodic_hills` breakdown, and H4 `k_RANS` vs. `k_DNS` attribution).
- **[`docs/DATA_CARD.md`](docs/DATA_CARD.md)** — Structured data card (Gebru et al., 2021) for the McConkey et al. (2021/2024) curated DNS/LES dataset (SHA-256 checksums, case counts, physical caveats, splits, CC BY 4.0 attribution) and the non-physical synthetic square-duct verification harness.
- **[`docs/MODEL_CARDS.md`](docs/MODEL_CARDS.md)** — Structured model cards (Mitchell et al., 2019) for every registered closure in `MODEL_REGISTRY` and `CFDNet` PINN (intended use, out-of-scope regimes, symmetry/realizability guarantees, per-model limitations, and exact reproduction commands).
- **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)** — Scenario-by-scenario execution cookbook, registered model comparison table (`MODEL_REGISTRY`), and CPU/CUDA hardware telemetry schema.
- **[`CONTRIBUTING.md`](CONTRIBUTING.md)** — Contributor guidelines (`uv` workflow, `feature/* -> develop -> main`, `float64`/`float32` physics gates, and pre-PR checklist).

---

## Hardware Telemetry & Memory Profile

Both TBNN (`src/pipelines/tbnn_runner.py`) and PINN (`src/pipelines/pinn_runner.py`) runners automatically emit `hardware_telemetry.json` via [`src/utils/telemetry.py`](src/utils/telemetry.py) (stdlib `time`/`tracemalloc`/`ctypes` + `torch.cuda`, optional `psutil`, zero extra mandatory dependencies and zero per-batch CUDA syncs). *(See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md#hardware-telemetry--memory-profiling) for the complete `hardware_telemetry.json` schema and regression triage guide.)*

<details>
<summary><b>View Local RTX 3050 Hardware Telemetry Command &amp; Memory Profile Table</b></summary>

For test-level profiling and leak checks, pass `--telemetry` to `pytest`:

```bash
uv run pytest -v --telemetry tests/integration/test_tbnn_pipeline.py
```

Measured locally on **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (CUDA `13.2`, Python `3.12.16`, Windows 11):

| Workload (Real Local Measurement) | Device / Dtype | Wall Time | Peak CPU Alloc | Peak CUDA VRAM (`max_allocated`) | Peak CUDA Reserved (`max_reserved`) | Leak / Stability Check |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`DeepEnsembleTBNN` (Wu-47, M=5, 146k params, 48×48 duct, 6 ep × 2 sequential runs + eval)** | `cuda` / `float32` | `20.68 s` | `20.91 MiB` | **`27.27 MiB`** | **`38.00 MiB`** | `0.00 MiB` residual VRAM (0 leak across rounds) |
| **`ResidualTBNN` (Pope-5, 20×20 duct, 12 epochs, CPU stability guard)** | `cpu` / `float32` | `0.98 s` | `0.57 MiB` | `0.00 MiB` | `0.00 MiB` | `cpu_rss_monotonic_growth = false` (`RSS Δ = -12.01 MiB`) |
| **`CFDNet` Modified MLP PINN (`cavity_re100_primitive`, 13.3k params, 50 Adam epochs, 2nd-order autograd)** | `cuda` / `float32` | `17.36 s` (`346.3 ms/ep`) | `67.92 MiB` | **`475.40 MiB`** | **`488.00 MiB`** | `rss_slope = 0.0029 MiB/ep` (`monotonic_growth = false`) |

</details>

---

## Real Kaggle Data & OpenFOAM Integration

Datasets are never committed to Git, and this repository ships a **pure-Python cross-platform OpenFOAM ASCII bridge** ([`src/io/openfoam.py`](src/io/openfoam.py), zero local OpenFOAM compilation required, plus automatic ParaView `.vtk` export on every PINN run). Heavy native toolchains (`wmake`/C++ and Rust `PyO3`/`maturin`) live in the companion repositories listed in [The Ecosystem](#the-ecosystem), sharing the `tbnn_openfoam.pt` and `tbnn_weights.json` (ABI v1.1) contracts.

<details>
<summary><b>1. Cross-Platform Kaggle CLI &amp; Downloader (McConkey et al., 2021)</b></summary>

Configure Kaggle CLI 2.x (`~/.kaggle/access_token` or `KAGGLE_API_TOKEN`) or legacy `kaggle.json`, then fetch only the required tabular CSVs (~850 MB):

```bash
# Direct Kaggle CLI (recommended):
kaggle datasets download -d ryleymcconkey/ml-turbulence-dataset -f REF.csv -p data/raw/mcconkey --unzip
kaggle datasets download -d ryleymcconkey/ml-turbulence-dataset -f komegasst.csv -p data/raw/mcconkey --unzip
uv run python scripts/data/prepare_mcconkey_duct.py --raw-dir data/raw/mcconkey --output-dir data/processed/square_duct --rans-model komegasst

# Or via the Python wrapper (delegates to kaggle CLI + records manifest.json + prepares .npz):
uv run python scripts/data/download_kaggle_dataset.py --dataset mcconkey-turbulence --prepare-duct

# Train on real McConkey DNS square duct (single generation or full suite):
uv run python run.py --method tbnn --config configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_mcconkey_duct.yaml
uv run python scripts/run_benchmark_suite.py --suite configs/turbulence/suites/leave_re_out_mcconkey_duct.yaml
```

</details>

<details>
<summary><b>2. OpenFOAM ASCII Field I/O, Direct Case Inference &amp; Native Export</b></summary>

```bash
# Run a priori TBNN inference directly on an OpenFOAM ASCII time directory (writes b_tbnn, R_tbnn, nut_tbnn)
uv run python scripts/openfoam/predict_openfoam_case.py --checkpoint outputs/runs/<tbnn_run>/checkpoints/best.pt --time-dir case/1000

# Export trained TBNN to TorchScript (LibTorch / cfd-openfoam-tbnn) and portable JSON ABI v1.1 (cfd-kernels-rs)
uv run python scripts/openfoam/export_tbnn_openfoam.py --checkpoint outputs/runs/<tbnn_run>/checkpoints/best.pt
```

- Native OpenFOAM ASCII reader/writer (`volScalarField`, `volVectorField`, `volTensorField`, `volSymmTensorField`) with explicit `fvc::grad(U)` transpose handling lives in [`src/io/openfoam.py`](src/io/openfoam.py).
- ParaView `.vtk` export is generated automatically on every PINN run.
- Companion native repositories sharing `tbnn_openfoam.pt` and `tbnn_weights.json` (ABI v1.1): **[`cfd-openfoam-tbnn`](https://github.com/will-theodoro/cfd-openfoam-tbnn)** (OpenFOAM-11 C++17 `RASModel` & `tbnnFoam` with opt-in `USE_RUST_KERNELS` and `USE_LIBTORCH`) and **[`cfd-kernels-rs`](https://github.com/will-theodoro/cfd-kernels-rs)** (Rust `PyO3`/`maturin` + C-ABI v1.1 for fast OpenFOAM field I/O, `float64` tensor algebra, and zero-LibTorch TBNN + UQ inference).

</details>

---

## Extensible & Reproducible Architecture

To make every milestone from **Ling et al. (2016) through 2026** independently traceable and reproducible for external researchers, configurations and models are organized **chronologically by turbulence-closure generation** (`gen0` → `gen5`) while sharing a single verified physics core, evaluation harness, and cross-generation suite runner ([`configs/turbulence/README.md`](configs/turbulence/README.md), [`src/README.md`](src/README.md), [`scripts/README.md`](scripts/README.md), [`tests/README.md`](tests/README.md)). New closures and CFD solvers plug cleanly into [`src/core/registry.py`](src/core/registry.py) via `@MODEL_REGISTRY.register(...)` and `@METHOD_REGISTRY.register(...)`.

<details>
<summary><b>Browse Repository Directory Tree</b></summary>

```text
cfd-torch-labs/
├── configs/                                  # Hydra + OmegaConf config tree (see configs/README.md & configs/turbulence/README.md)
│   ├── config.yaml / pinn_config.yaml        # Hydra root entry configs for Track 2 (TBNN) and Track 1 (PINN)
│   ├── dataset/ features/ model/ training/   # Reusable Hydra groups (zero split duplication across generations)
│   ├── pinn/                                 # Track 1: Re=100 (primitive & streamfunction) and Re=400 cavity PINNs
│   └── turbulence/                           # Track 2: Chronological Hydra presets (gen0 -> gen5) + suites/
├── src/                                      # See src/README.md
│   ├── core/registry.py                      # MODEL_REGISTRY & METHOD_REGISTRY
│   ├── physics/
│   │   ├── navier_stokes.py                  # 2D NS residuals, vorticity, Kovasznay exact solution
│   │   └── turbulence/                       # kinematics, Pope-5/10, Wu-47, conservative g1>0 split, Lumley realizability
│   ├── models/
│   │   ├── pinn/                             # CFDNet (MLP, Modified MLP, Fourier features)
│   │   └── turbulence/                       # base (Gen 0), ling2016 (Gen 1), wu2018_residual & uq_ensemble (Gen 2)
│   ├── solvers/duct_secondary_rans.py        # PyTorch spectral DST-I a posteriori duct secondary-flow solver
│   ├── pipelines/                            # pinn_config/runner/evaluation, tbnn_config/runner, benchmark_suite
│   ├── io/openfoam.py                        # Cross-platform OpenFOAM ASCII field reader/writer + optional Rust bridge
│   ├── benchmarks/                           # Ghia et al. (1982) & duct anisotropy / 5-DoF UQ calibration metrics
│   ├── data/                                 # pinn_sampler.py & turbulence_dataset.py (synthetic + McConkey .npz)
│   └── utils/                                # Reproducibility, hardware telemetry (CPU/VRAM), & visualizations
├── scripts/                                  # See scripts/README.md
│   ├── data/                                 # download_kaggle_dataset.py, prepare_mcconkey_duct.py
│   ├── openfoam/                             # export_tbnn_openfoam.py, predict_openfoam_case.py
│   ├── run_benchmark_suite.py                # One-command multi-generation reproduction
│   └── benchmark_gpu.py                      # CPU/CUDA throughput benchmark
├── tests/                                    # Automated CPU + CUDA suites in physics/, models/, solvers/, utils/, docs/, integration/
├── docs/                                     # Reproducibility guide & EN/PT-BR Markdown sources (static KaTeX site & figures on gh-pages)
└── run.py                                    # Unified CLI (`--list-methods`, `--method pinn|tbnn`)
```

</details>

---

## Feedback & Open Technical Questions

CFD/OpenFOAM engineers and SciML researchers are welcome to open a [**GitHub Discussion**](https://github.com/will-theodoro/cfd-torch-labs/discussions) or [**Issue**](https://github.com/will-theodoro/cfd-torch-labs/issues) with critiques, solver experience, or benchmarks on three concrete open fronts:

1. **Stabilizing $\nabla \cdot b_{ij}$ in 3D separated flows in OpenFOAM-11:** best practices for implicit/explicit $\nu_t^*$ splitting, under-relaxation, and discretization when coupling nonlinear closures into `simpleFoam` / `tbnnNonlinearKE`.
2. **TKE transport correction ($R_k$) & SpaRTA closures:** overcoming the ~40% error ceiling from the $k_{\text{RANS}}$ vs. $k_{\text{DNS}}$ discrepancy via $k$-corrective frozen-RANS transport residuals ($R_k$) and sparse symbolic discovery.
3. **Zero-LibTorch JSON / C-ABI bridge critiques:** reviewing our `tbnn_weights.json` (ABI v1.1) + Rust C-ABI interface between PyTorch and OpenFOAM C++17 for numerical parity, memory layout, and non-local/graph extensibility.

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
- **Wu, J., Xiao, H., Sun, R., & Wang, Q. (2019).** *Reynolds-averaged Navier–Stokes equations with explicit data-driven Reynolds stress closure can be ill-conditioned.* Journal of Fluid Mechanics, 869, 553–586.
- **Geneva, N., & Zabaras, N. (2019).** *Quantifying model form uncertainty in Reynolds-averaged turbulence models with Bayesian deep neural networks.* Journal of Computational Physics, 383, 125–147.
- **Kaandorp, M. L. A., & Dwight, R. P. (2020).** *Data-driven modelling of the Reynolds stress tensor using random forests with invariance.* Computers & Fluids, 202, 104497.
- **Schmelzer, M., Dwight, R. P., & Cinnella, P. (2020).** *Discovery of algebraic Reynolds-stress models using sparse symbolic regression.* Flow, Turbulence and Combustion, 104, 579–603.
- **Seitzer, M., Tavakoli, A., Antic, D., & Martius, G. (2022).** *On the pitfalls of heteroscedastic uncertainty estimation with probabilistic neural networks.* International Conference on Learning Representations (ICLR).

### Benchmarks & DNS/RANS Turbulence Datasets
- **Ghia, U., Ghia, K. N., & Shin, C. T. (1982).** *High-Re solutions for incompressible flow using the Navier–Stokes equations and a multigrid method.* Journal of Computational Physics, 48(3), 387–411.
- **Pinelli, A., Uhlmann, M., Sekimoto, A., & Kawahara, G. (2010).** *Reynolds number dependence of mean flow structure in square duct turbulence.* Journal of Fluid Mechanics, 644, 107–122.
- **Pirozzoli, S., Modesti, D., Orlandi, P., & Grasso, F. (2018).** *Turbulence and secondary motions in square duct flow.* Journal of Fluid Mechanics, 840, 631–655.
- **McConkey, R., Yee, E., & Lien, F.-S. (2021).** *A curated dataset for data-driven turbulence modelling.* Scientific Data, 8, 255.
- **McConkey, R., Kalia, N., Yee, E., & Lien, F.-S. (2024).** *Realizability-informed machine learning for turbulence anisotropy mappings.* arXiv:2406.11603 (flat-plate boundary-layer extension in the curated Kaggle dataset).
- **Matai, R., & Durbin, P. A. (2019).** *Large-eddy simulation of turbulent flow over a parametric set of bumps.* Journal of Fluid Mechanics, 866, 503–525.

### Physics-Informed Neural Networks (PINNs)
- **Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019).** *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics, 378, 686–707.
- **Tancik, M., Srinivasan, P. P., Mildenhall, B., Fridovich-Keil, S., Raghavan, N., Singhal, U., Ramamoorthi, R., Barron, J. T., & Ng, R. (2020).** *Fourier features let networks learn high frequency functions in low dimensional domains.* Advances in Neural Information Processing Systems (NeurIPS), 33.
- **Wang, S., Teng, Y., & Perdikaris, P. (2021).** *Understanding and mitigating gradient flow pathologies in physics-informed neural networks.* SIAM Journal on Scientific Computing, 43(5), A3055–A3081.

### Configuration & Reproducibility Frameworks
- **Yadan, O. (2019).** *Hydra - A framework for elegantly configuring complex applications.* GitHub. [github.com/hydra-ecosystem/hydra](https://github.com/hydra-ecosystem/hydra)

---

## Datasets & Attribution

Every external dataset used in benchmarks is documented here with full license attribution and never redistributed inside this repository.

### McConkey et al. (2021) — *A curated dataset for data-driven turbulence modelling*
Created by **Ryley McConkey, Eugene Yee, and Fue-Sang Lien** (University of Waterloo):

- **Source (Kaggle):** [ryleymcconkey/ml-turbulence-dataset](https://www.kaggle.com/datasets/ryleymcconkey/ml-turbulence-dataset) (DOI: `10.34740/kaggle/dsv/2637500`)
- **Original Paper:** McConkey, R., Yee, E., & Lien, F.-S. (2021). *A curated dataset for data-driven turbulence modelling*. Scientific Data, 8(1), 255. DOI: [10.1038/s41597-021-01034-2](https://doi.org/10.1038/s41597-021-01034-2) (29 cases across 5 flow families). The current Kaggle release also includes 9 zero-pressure-gradient flat-plate cases (`fp_*`) analyzed in McConkey, Kalia, Yee & Lien (2024, [arXiv:2406.11603](https://arxiv.org/abs/2406.11603)), totaling 38 cases across 6 families.
- **Data License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Modifications:** The original data are **not redistributed** in this repository. Users fetch the raw CSVs directly from Kaggle; local scripts (`scripts/data/prepare_mcconkey_duct.py`, `scripts/data/prepare_mcconkey_all.py`) filter flow cases, convert fields into Pope/Ling tensor conventions, compute nondimensional invariants, and pack arrays into local git-ignored `.npz` tensors for PyTorch training.

> **Licensing Note:** The MIT license of this repository applies exclusively to its source code. Each external dataset remains governed by its original license (e.g., CC BY 4.0 for McConkey et al., 2021).

```bibtex
@article{mcconkey2021curated,
  title={A curated dataset for data-driven turbulence modelling},
  author={McConkey, Ryley and Yee, Eugene and Lien, Fue-Sang},
  journal={Scientific Data},
  volume={8},
  number={1},
  pages={255},
  year={2021},
  publisher={Nature Publishing Group},
  doi={10.1038/s41597-021-01034-2}
}

@Misc{Yadan2019Hydra,
  author =       {Omry Yadan},
  title =        {Hydra - A framework for elegantly configuring complex applications},
  howpublished = {Github},
  year =         {2019},
  url =          {https://github.com/hydra-ecosystem/hydra}
}
```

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
