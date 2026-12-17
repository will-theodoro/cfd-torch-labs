# Confirmatory Benchmark Report — `protocol-v1.1` (10 Disjoint Seeds)

- **Protocol Version:** `1.1.0` (`protocol-v1` + Amendment 1, tagged `protocol-v1.1` at `68fb4cd` prior to execution)
- **Execution Commit SHA:** `f54251e` (`develop`, including bit-exact `CUDAGraph` + `split_cache` PR #72 verified at `0.000e+00` RMSE diff on seeds `1001`/`1002`)
- **Date:** `2026-12-16`
- **Hardware & Precision Lock:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`CUDA 13.2`, Python `3.12.16`, `torch 2.15.0+cu132`), `float32` training / `float64` physics & evaluation, `deterministic: true`
- **Confirmatory Seed Schedule (`n = 10`, zero overlap with exploratory `[42, 123, 7, 2024, 99]`):** `[1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010]`
- **Exclusions:** **0 excluded seeds** (`50/50` LGO runs + `10/10` duct runs completed with finite losses and predictions; H4 solver non-convergence at `max_iter=4000` is disclosed explicitly in Section 3 per `docs/PROTOCOL.md` Section 6).

---

## 1. Confirmatory Hypothesis Verdicts (`H1`–`H5`)

Multiplicity control uses **Holm–Bonferroni** step-down adjustment at $\alpha_{\text{FWER}} = 0.05$ across the `m = 4` directional confirmatory hypotheses (`H1`, `H3a`, `H3b`, `H4`); `H2` is evaluated separately via paired TOST (`90% CI` against $\Delta_{\text{eq}} = \pm 0.010$), and `H5` is explicitly exploratory (unadjusted).

| ID | Type | Comparison & Primary Metric | Paired $\bar{\Delta} \pm s_\Delta$ | 95% CI (or 90% TOST CI) | Cohen's $d_z$ | Raw $p$ | Holm $p$ | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **H1** | Superiority | `LingTBNN(Wu-47)` vs. `LingTBNN(Pope-5)` — LGO Frob. RMSE ($\delta_{\min} = 0.010$) | `-0.0194 ± 0.0050` (`10/10`) | `[-0.0229, -0.0158]` | `-3.91` | `0.0020` | **`0.0059`** | **CONFIRMED** |
| **H2** | Equivalence (TOST) | `ResidualTBNN` vs. `LingTBNN(Wu-47)` — LGO Frob. RMSE ($\Delta_{\text{eq}} = \pm 0.010$) | `+0.0084 ± 0.0059` (`9/10` worse) | 90% CI `[+0.0050, +0.0119]` | `+1.43` | `p_TOST = 0.2139` | — | **NOT EQUIVALENT** *(TOST failed; compact MLP outperformed larger single ResNet)* |
| **H3a** | Non-Inferiority | `DeepEnsembleTBNN` vs. `LingTBNN(Wu-47)` — LGO Frob. RMSE ($H_0: \mu_\Delta > +0.005$) | `-0.0088 ± 0.0041` (`10/10` better) | `[-0.0117, -0.0059]` | `-2.16` | `0.0010` *(1-sided)* | **`0.0039`** | **CONFIRMED** *(strictly superior, not just non-inferior)* |
| **H3b** | Superiority | Weighted vs. Unweighted 5-DoF Conformal `\|cov - 0.95\|` + finite `MPIW` | `-0.0126 ± 0.0036` (`10/10` better) | `[-0.0151, -0.0100]` | `-3.50` | `0.0020` | **`0.0059`** | **CONFIRMED** (`94.23%` vs. `97.02%`, `MPIW = 0.3180`, `10/10` finite) |
| **H4** | Superiority | `DeepEnsembleTBNN` `duct_Re2000` (`96×96` stretched, `k_RANS`) — `rel_L2 < 0.75` & `corr > 0.80` | `rel_L2 = 73.88% ± 1.61%`<br>`corr = 0.8384 ± 0.0087` | `[72.73%, 75.03%]`<br>`[0.8322, 0.8446]` | `-0.70` *(vs `0.75`)*<br>`+4.42` *(vs `0.80`)* | `0.0332` *(composite 1-sided)* | **`0.0332`** | **CONFIRMED WITH CAVEAT** *(beats Boussinesq `100%` `10/10` $p=0.0020$; see `0/10` solver convergence & `k_DNS` arm below)* |
| **H5** | *Exploratory* | `Wu2019OptimalNutTBNN` vs. `ResidualTBNN` — `b_opt_lin_rmse` / `b_perp_rmse` | `-0.0153 ± 0.0068` (`10/10`)<br>`-0.0047 ± 0.0062` (`8/10`) | `[-0.0202, -0.0105]`<br>`[-0.0091, -0.0003]` | `-2.27`<br>`-0.76` | `0.0020`<br>`0.0410` | *(unadjusted)* | *Exploratory support (confounded by `lambda_nut_star` supervision)* |

---

## 2. Leave-Geometry-Out `periodic_hills` — Pooled & Per-Case Breakdown (`n = 10` Seeds)

Command: `uv run --no-sync python scripts/run_benchmark_suite.py --suite configs/turbulence/suites/leave_geometry_out_mcconkey_hills.yaml --device cuda` (total wall time `25m09s`, `50/50` runs, `0.00%` post-projection unrealizable across all arms and seeds).

### Pooled Test Results (`73,755` Unseen Separated-Flow Cells)

| Model (Generation / Ablation) | Test Frob. RMSE ↓ (`mean ± std [95% CI]`) | Paired $p$ vs Gen 1a | vs. Exact Boussinesq (`0.2770`) | vs. Real SST `nut_rans` (`0.2756`) | $b^{\text{opt}}$ RMSE ↓ | $b^{\perp}$ RMSE ↓ | UQ 68/95% Cov. (ECE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exact Linear Boussinesq** ($C_\mu = 0.09$) | `0.2770` | — | — | — | — | — | — |
| **Real $k$-$\omega$ SST Baseline** (`nut_rans`) | `0.2756` | — | `+0.5%` | — | — | — | — |
| **Gen 1a — `LingTBNN` (2016, LeakyReLU, Pope-5, 7.0k)** | `0.2265 ± 0.0029 [±0.0020]` | ref | `+18.2% ± 1.0%` | `+17.8% ± 1.0%` | `0.1074 ± 0.0234` | `0.2369 ± 0.0105` | — |
| **Gen 1b — `LingTBNN` (Ablation: Wu-47, 8.3k)** | `0.2072 ± 0.0040 [±0.0029]` | `0.0020` (10/10) | `+25.2% ± 1.5%` | `+24.8% ± 1.5%` | `0.0698 ± 0.0037` | `0.2021 ± 0.0050` | — |
| **Gen 2a — `ResidualTBNN` (Wu-2018, 47-inv, 37.6k)** | `0.2156 ± 0.0073 [±0.0052]` | `0.0039` (9/10) | `+22.2% ± 2.6%` | `+21.8% ± 2.7%` | `0.0742 ± 0.0065` | `0.2130 ± 0.0064` | — |
| **Gen 2b — `Wu2019OptimalNutTBNN` ($\nu_t^*$ + ortho $b^\perp$, 37.6k)** | `0.2168 ± 0.0063 [±0.0045]` | `0.0078` (9/10) | `+21.7% ± 2.3%` | `+21.3% ± 2.3%` | `0.0589 ± 0.0018` | `0.2083 ± 0.0063` | — |
| **Gen 2c — `DeepEnsembleTBNN` (Wu-47 + Bootstrapped + Weighted Conformal UQ)** | **`0.1983 ± 0.0017 [±0.0012]`** | **`0.0020` (10/10)** | **`+28.4% ± 0.6%`** | **`+28.0% ± 0.6%`** | **`0.0587 ± 0.0020`** | **`0.1932 ± 0.0020`** | Raw `68.1%/83.3%` (`0.079`)<br>Unw `97.0%` · **W-Conf `94.2%`** (`MPIW=0.318`) |

### Per-Case Mean Frobenius RMSE Across All 5 Steepness Cases (`14,751` Cells Each)

| Model | `phll_case_0p5` | `phll_case_0p8` | `phll_case_1p0` | `phll_case_1p2` | `phll_case_1p5` | Macro-Avg (H1 $\bar{\Delta} = -0.0194$, $d_z = -3.91$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gen 1a — `LingTBNN` (Pope-5)** | `0.2200` | `0.2244` | `0.2316` | `0.2269` | `0.2296` | `0.2265` |
| **Gen 1b — `LingTBNN` (Wu-47)** | `0.2034` | `0.2053` | `0.2103` | `0.2069` | `0.2098` | `0.2071` |
| **Gen 2a — `ResidualTBNN` (Wu-47)** | `0.2118` | `0.2158` | `0.2187` | `0.2148` | `0.2166` | `0.2156` |
| **Gen 2b — `Wu2019OptimalNutTBNN`** | `0.2142` | `0.2164` | `0.2196` | `0.2161` | `0.2176` | `0.2168` |
| **Gen 2c — `DeepEnsembleTBNN` (Wu-47)** | **`0.1963`** | **`0.1986`** | **`0.2020`** | **`0.1968`** | **`0.1980`** | **`0.1983`** |

**Key LGO Scientific Insight vs. Earlier 5-Seed Exploratory Run:** On the 5 exploratory seeds, single-model `LingTBNN (Wu-47)` happened to match `DeepEnsembleTBNN` (`0.1984` vs `0.1990`). Across **10 strictly disjoint confirmatory seeds**, `LingTBNN (Wu-47)` regressed to its true OOD mean (`0.2072 ± 0.0040`), while `DeepEnsembleTBNN` remained rock-steady at **`0.1983 ± 0.0017`**, winning **10/10 seeds** over every single-model architecture and **5/5 individual hill steepness cases**!

---

## 3. H4 — Real Stretched-Mesh Square-Duct *A Posteriori* Validation (`Re = 2000`, `n = 10` Seeds)

Config: `configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_mcconkey_duct.yaml` with `deterministic=true`, seeds `[1001..1010]`, `frozen-RANS` 2D stretched-mesh (`96×96`, 8.15:1 wall stretching) solver (`aposteriori_max_iter = 4000`, total wall time `24m07s`).

- ***A Priori* Performance (`n = 10` seeds):** Frobenius RMSE = **`0.2109 ± 0.0007`** (`+66.6%` vs `0.6320` exact Boussinesq), $b_{22}-b_{33}$ $R^2 =$ **`0.6659 ± 0.0024`**, `0.00%` post-projection unrealizable, raw UQ 95% coverage = `93.7%` (`ECE = 0.052`).
- **DNS-Driven Reference Solver (`b_ref + k_ref`):** `5.71%` rel-$L_2$ (`r = 0.9989` vs DNS `u_ref`, peak `0.0095` vs `0.0098` DNS; `res = 1.49e-4` at `max_iter = 4000`).
- **Linear Boussinesq / $k$-$\omega$ SST:** `100.0%` rel-$L_2$ ($V = W = 0$, misses all 8 Prandtl corner vortices).
- **Primary `k_RANS` Arm (`DeepEnsembleTBNN`, `n = 10` seeds):**
  - Secondary speed rel-$L_2$: **`73.88% ± 1.61%`** (`95% CI [72.73%, 75.03%]`, beats `100%` Boussinesq on `10/10` seeds with $d_z = -16.23, p = 0.0020$; beats tightened threshold `< 0.75` on `6/10` seeds, one-sided $p = 0.0332$, $p_{\text{Holm}} = 0.0332$).
  - Secondary velocity correlation `vw_corr`: **`0.8384 ± 0.0087`** (`95% CI [0.8322, 0.8446]`, exceeds `> 0.80` on **`10/10` seeds**, one-sided $p = 0.00098$, $d_z = +4.42$).
- **Mandatory Convergence Disclosure (`docs/PROTOCOL.md` Section 6):**
  - At `aposteriori_max_iter = 4000`, strict solver tolerance was **not** met (`converged = 0/10` for both `k_RANS` and `k_DNS` arms); final normalized PDE residuals reached `3.19e-4`–`7.79e-4` (`k_RANS`) and `<= 3.89e-4` (`k_DNS`), compared to `1.49e-4` for the DNS-driven reference solver.
- **Mandatory Diagnostic `k_DNS` (`k_ref`) Attribution Arm — Mechanistic Finding:**
  - Substituting exact DNS `k_ref` into the exact same TBNN `b_pred` **worsened** velocity error and correlation (`rel_L2 = 76.43% ± 1.89%`, `vw_corr = 0.5192 ± 0.0165`) relative to `k_RANS` (`73.88%`, `0.8384`), despite `b_ref + k_ref` achieving `5.71%` (`r = 0.9989`).
  - **Physical interpretation:** Because `k_DNS` exhibits substantially sharper near-wall gradients and higher near-wall TKE than `k_RANS` (`39.93%` rel-$L_2$ discrepancy), multiplying noisy *a priori* `b_pred` by sharp `k_DNS` amplifies the 2nd-derivative vorticity source $\nabla^2(2 k b)$. This empirically demonstrates that replacing $k$ alone is insufficient without smoother / solver-in-the-loop model-consistent $b_{ij}$ training (Phase 4) and coupled 3D $R_k$ TKE transport modeling (Phase 2 & Phase 5 OpenFOAM-11).
