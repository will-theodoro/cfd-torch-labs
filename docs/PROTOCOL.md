# Experimental & Confirmatory Evaluation Protocol — `cfd-torch-labs`

- **Version:** `1.1.0` (`protocol-v1` + Amendment 1, pre-confirmatory)
- **Date:** `2026-12-15` *(original freeze: `2026-12-14`)*
- **Reference Base Commit SHA:** `398119671f40282412bc7a6405339af1ad65fe1e` (`develop` prior to `protocol-v1` freeze PR) `[measured]` (`git rev-parse HEAD`)
- **Authors:** Wiliam Teodoro Silva (`CITATION.cff`) `[code]`
- **Status:** `status: amended` *(originally frozen at `protocol-v1` prior to confirmatory 10-seed execution; Amendment 1 logged transparently in Section 8 prior to running any confirmatory seeds `[1001..1010]`, preserving locked seeds `[1001..1010]`, H2 TOST margin $\Delta_{\text{eq}} = \pm 0.010$, and CUDA `float32` train / `float64` physics-solver-eval with `deterministic: true`)*

### Provenance Legend
Every factual statement in this document is annotated with its provenance source:
- `[code]` — verified directly from repository source/config files (`path:line`).
- `[measured]` — measured directly in the local environment via an explicit command.
- `[README]` — reported in the root `README.md` from prior local runs (never promoted to `[measured]` without re-execution).
- `[literature]` — external peer-reviewed source (authors, year, journal/DOI).
- `[unverified]` — pending verification or local execution prior to freezing `protocol-v1`.

---

## 1. Temporal Honesty

### (A) Exploratory Results to Date (**EXPLORATORY / POST HOC**)

All benchmark numbers currently reported in `README.md` were obtained **prior to this protocol** during iterative architecture and pipeline development and are therefore strictly classified as **EXPLORATORY / POST HOC** (never pre-registered):

1. **Square-duct Leave-Re-Out (`configs/dataset/mcconkey_duct.yaml`, unseen $Re = 2000$, $96\times 96$ stretched mesh):**
   - Single-seed exploratory runs reported Frobenius RMSE `0.2581` (`LingTBNN`, Pope-5) and `0.2103` (`DeepEnsembleTBNN`, Wu-47) vs. `0.6320` exact linear Boussinesq (`66.7%` reduction), plus 2D stretched-mesh *a posteriori* velocity correlation `r = 0.8456` (`66.92%` rel-$L_2$) vs. real DNS `u_ref`, while the same solver driven by DNS `(b_ref, k_ref)` reached `9.29%` rel-$L_2$ (`r = 0.9986`) `[README]`.
2. **Periodic-Hills Leave-Geometry-Out (`configs/dataset/mcconkey_lgo_periodic_hills.yaml`, 5 exploratory seeds `[42, 123, 7, 2024, 99]`):**
   - Exploratory 5-seed runs on unseen `periodic_hills` (`73,755` cells `[measured]`) reported mean test Frobenius RMSE `0.2267 ± 0.0017` (Gen 1a `LingTBNN` Pope-5), `0.1984 ± 0.0056` (Gen 1b `LingTBNN` Wu-47), `0.2142 ± 0.0041` (Gen 2a `ResidualTBNN`), `0.2159 ± 0.0050` (Gen 2b `Wu2019OptimalNutTBNN`), and `0.1990 ± 0.0010` (Gen 2c `DeepEnsembleTBNN`), with exact two-sided sign-flip permutation $p = 0.0625$ (5/5 wins) `[README]`.
   - Because $p_{\min}(5) = 2 / 2^5 = 0.0625 > 0.05$, those 5-seed runs are mathematically underpowered for $\alpha = 0.05$ inference `[code]` (`src/pipelines/benchmark_suite.py:36-74`).

### (B) Confirmatory Protocol v1 (**FROZEN — `protocol-v1`**)

- **Strictly Disjoint Confirmatory Seed Schedule ($n = 10$, frozen):**
  `confirmatory_seeds = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010]`
  - **Disjointness:** Zero overlap with the 5 exploratory seeds `[42, 123, 7, 2024, 99]`.
  - **Statistical Power Justification:** For an exact two-sided paired sign-flip permutation test (`_paired_permutation_p_value`, `[code]` `src/pipelines/benchmark_suite.py:222-241`), the minimum attainable $p$-value is $p_{\min}(n) = 2 / 2^n$:
    - $n = 5 \implies p_{\min} = 2 / 32 = 0.0625 > 0.05$ (cannot reject $H_0$ at $\alpha = 0.05$).
    - $n = 6 \implies p_{\min} = 2 / 64 = 0.03125 < 0.05$ (minimum for $\alpha = 0.05$, implemented as `MIN_SEEDS_ALPHA_005 = 6` `[code]` `src/pipelines/benchmark_suite.py:32`).
    - $n = 10 \implies p_{\min} = 2 / 1024 = 0.001953$ (supports Holm–Bonferroni multiplicity adjustment across confirmatory hypotheses while keeping $t_{0.975,9} = 2.2622$ `[code]` `src/pipelines/benchmark_suite.py:212`).
- **Frozen Manifest Alignment (`[code]`):** `configs/turbulence/suites/leave_geometry_out_mcconkey_hills.yaml:9` now sets `seeds: [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010]` and appends `deterministic=true` to all 5 arm entries (replacing the earlier exploratory-overlapping seed list prior to tagging `protocol-v1`).
- **Frozen Artifact Checksums (`[measured]` via `hashlib.sha256`):**
  - `uv.lock`: `2857eabba5707cabca2d8444b2a4749def5072dfdbeb1641b848cb0cc5e78913` *(Amendment 1: synced optional `notebooks` extra only; zero runtime/dev package changes from `protocol-v1` digest `1763f4f91172e170d53bdcc146e63f94dd9a55a03bd41bdca1dea95bd573fcef`)*
  - `configs/turbulence/suites/leave_geometry_out_mcconkey_hills.yaml`: `d55c7e6af3adc0153df4fd4a0beafe04944f1efa0ebdff59d5a0ee4956a1fcf9`
  - `configs/dataset/mcconkey_lgo_periodic_hills.yaml`: `473df6cc2317c5bcf11d81a4f25ac89d1c0376b410a2577bb4760b47eefc2c25`
  - `configs/dataset/mcconkey_duct.yaml`: `e7dc4e16d7b4fb44a56a037493e64ba98a19d85e3b0bd1fe80890efd94403c15`
- **Freeze Governance (`protocol-v1`):**
  1. Confirmatory runs MUST be executed **only after** `protocol-v1` is tagged on `develop`.
  2. Any post-freeze modification to seeds, margins, datasets, or configs MUST be logged in Section 8 before interpreting affected runs.

---

## 2. Hypotheses

Each hypothesis specifies the manipulated variable, comparison arms, primary metric, direction, minimum meaningful effect / equivalence margin, and statistical test.

| ID | Class | Manipulated Variable & Arms | Primary Metric | Direction & Margin | Statistical Test |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1** *(Features)* | Confirmatory | Invariant representation (`wu47` vs. `pope5`) on identical `LingTBNN` (`8×30` `LeakyReLU`) in LGO `periodic_hills` (`configs/dataset/mcconkey_lgo_periodic_hills.yaml`) `[code]` | Test Frobenius RMSE (`rmse_frobenius` in `src/benchmarks/duct_anisotropy.py:57`) `[code]` | `RMSE(Wu-47) < RMSE(Pope-5)` by at least $\delta_{\min} = 0.010$ (`~3.6%` of Boussinesq `0.2770` `[README]`) | Two-sided paired exact sign-flip permutation (`n=10`) + Holm–Bonferroni |
| **H2** *(Architecture)* | Confirmatory | Architecture (`ResidualTBNN` vs. `LingTBNN` both with `wu47`) in LGO `periodic_hills` `[code]` | Test Frobenius RMSE (`rmse_frobenius` in `src/benchmarks/duct_anisotropy.py:57`) `[code]` | Equivalence within symmetric margin $\Delta_{\text{eq}} = \pm 0.010$ (`~3.6%` of Boussinesq `0.2770` `[README]`, aligned with H1 $\delta_{\min} = 0.010$; **post-observation exploratory choice** disclosed in Amendment 1: chosen after observing ~`0.0158` exploratory degradation so it cannot pass as equivalent, meaning H2 is expected to fail TOST if that effect persists) | Paired **TOST** (two one-sided tests on paired seed differences $\Delta_s$ at $\alpha = 0.05$) |
| **H3** *(UQ under Shift)* | Confirmatory | Uncertainty-quantified ensemble (`DeepEnsembleTBNN` M=5 + weighted conformal) vs. single-model `LingTBNN` (`wu47`) & unweighted split-conformal in LGO `periodic_hills` `[code]` | (a) `rmse_frobenius` (`duct_anisotropy.py:57`); (b) 5-DoF `conformal_coverage_weighted` vs. `conformal_coverage_unweighted` & `conformal_mpiw` (`src/physics/turbulence/conformal_uq.py:264`) `[code]` | (a) **Non-inferiority** on mean RMSE ($H_0: \mu_\Delta > +0.005$ vs. $H_1: \mu_\Delta \le +0.005$); (b) **Superiority** on calibration error `\|cov_weighted - 0.95\| < \|cov_unweighted - 0.95\|` with finite `conformal_mpiw` *(explicitly acknowledging exchangeability violation under cross-geometry shift and use of Tibshirani et al. 2019 weighted conformal `[literature]`)* | (a) One-sided paired exact permutation non-inferiority test on $\Delta_s - 0.005$ (`n=10`); (b) Paired exact permutation (`n=10`) + Holm–Bonferroni |
| **H4** *(A Posteriori Duct)* | Confirmatory | Nonlinear closure (`DeepEnsembleTBNN` Wu-47 & `ImplicitRansTBNN`) vs. non-trivial secondary-flow threshold and trivial linear baseline ($V=W=0$, `100%` rel-$L_2$) on unseen McConkey square duct $Re=2000$ (`96×96` stretched mesh) `[code]` | Secondary velocity rel-$L_2$ & correlation vs. DNS `u_ref` (`tbnn_vs_dns_speed_rel_l2`, `tbnn_vs_dns_vw_corr` in `src/solvers/duct_secondary_rans.py:1138-1149`) `[code]` | *(Amendment 1, tightened pre-execution)* Primary (`k_RANS`): `rel_L2 < 0.75` ($\ge 25\%$ error reduction below trivial Boussinesq `1.0`) **and** `corr > 0.80` under declared `frozen-RANS` (`96×96` stretched) / `semi-coupled` (uniform 2D) regimes; **mandatory diagnostic attribution arm (`k_DNS = k_ref`)** reported alongside the DNS-driven solver floor (`9.29%` rel-$L_2$, `r = 0.9986`) to decouple $b_{ij}$ error from the `39.93%` $k_{\text{RANS}}$ discrepancy | Paired exact permutation (`n=10`) vs. tightened threshold (`rel_L2 = 0.75`, `corr = 0.80`) & Boussinesq (`1.0`) + Holm–Bonferroni |
| **H5** *(Exploratory / Mechanistic)* | **Exploratory** | Wu et al. (2019) dual-head `Wu2019OptimalNutTBNN` vs. `ResidualTBNN` (`wu47`) in LGO `periodic_hills` `[code]` | `b_opt_lin_rmse` & `b_perp_rmse` (`evaluate_wu2019_conditioning` in `src/benchmarks/duct_anisotropy.py:329`) `[code]` | Lower `b_opt_lin_rmse` / `b_perp_rmse` and lower inter-seed variance *(explicitly **not** a primary confirmatory metric because `Wu2019OptimalNutTBNN` directly optimizes `b_opt_lin` via `lambda_nut_star` in `src/pipelines/tbnn_runner.py` `[code]`)* | Descriptive CI + unadjusted exploratory paired permutation |

---

## 3. Primary Metric & Unit of Analysis

- **Primary Metric Mapping (`[code]`):**
  - **H1, H2, H3a:** `evaluate_anisotropy_predictions()["rmse_frobenius"]` (`src/benchmarks/duct_anisotropy.py:57-94`), computed as $\sqrt{\frac{1}{N}\sum_{c=1}^N \|b_{\text{pred},c} - b_{\text{ref},c}\|_F^2}$.
  - **H3b:** `evaluate_weighted_conformal_5dof()` (`src/physics/turbulence/conformal_uq.py:264-391`), returning `conformal_coverage_unweighted`, `conformal_coverage_weighted`, and `conformal_mpiw` strictly over the 5 linearly independent components $(b_{11}, b_{22}, b_{12}, b_{13}, b_{23})$ of $\mathrm{Sym}_0(\mathbb{R}^3)$.
  - **H4:** `evaluate_aposteriori_duct_flow()["dns_u_ref_validation"]` (`src/solvers/duct_secondary_rans.py:1136-1149`), reporting `tbnn_vs_dns_speed_rel_l2`, `tbnn_vs_dns_vw_corr`, and `ref_solver_vs_dns_speed_rel_l2` alongside `k_RANS` vs. `k_DNS` attribution.
  - **H5 (exploratory):** `evaluate_wu2019_conditioning()` (`src/benchmarks/duct_anisotropy.py:329-382`).
- **Unit of Analysis:** The independent experimental unit is the **training random seed** ($n = 10$ paired seeds). Spatially adjacent CFD mesh cells within a flow case are strongly correlated and are **never** treated as independent observations for hypothesis testing.
- **Aggregation Across Multi-Case Test Sets (`periodic_hills`):** Because `periodic_hills` contains 5 steepness cases of equal cell count (`14,751` cells each, total `73,755` cells `[measured]`), every confirmatory report will present **both** the pooled metric (`overall_test`) and the **per-case macro-average** across `cases` (`phll_case_0p5` … `phll_case_1p5`) to prevent high-cell-count cases from masking per-case failures on general multi-geometry suites.

---

## 4. Splits & Anti-Leakage

- **Physical Case Splits (`[code]`):**
  - **Square Duct Leave-Re-Out (`configs/dataset/mcconkey_duct.yaml:4-13`):**
    - Train (5 cases, `46,080` cells `[measured]`): `duct_Re1100`, `duct_Re1500`, `duct_Re1800`, `duct_Re2600`, `duct_Re3500`.
    - Val (1 case, `9,216` cells `[measured]`): `duct_Re2900`.
    - Test (1 case, `9,216` cells `[measured]`): `duct_Re2000`.
  - **Periodic Hills Leave-Geometry-Out (`configs/dataset/mcconkey_lgo_periodic_hills.yaml:7-28`):**
    - Train (11 cases across 4 families, `470,220` cells `[measured]`): 5 `square_duct`, 4 `parametric_bumps` (`h20, h26, h38, h42`), `convdiv12600`, `cbfs13700`.
    - Val (3 cases, `264,908` cells `[measured]`): `duct_Re2900`, `bump_h31`, `convdiv20580`.
    - Test (5 cases, 100% unseen geometry, `73,755` cells `[measured]`): `phll_case_0p5`, `0p8`, `1p0`, `1p2`, `1p5`.
  - **CBFS Leave-Geometry-Out (`configs/dataset/mcconkey_lgo_cbfs.yaml:6-27`):**
    - Train (14 cases, `492,131` cells `[measured]`), Val (4 cases, `279,659` cells `[measured]`), Test (1 unseen geometry `cbfs13700`, `37,093` cells `[measured]`).
- **Automated Anti-Leakage Guards (`[code]`):**
  - `validate_physical_split` (`src/data/turbulence_dataset.py:67-109`) forbids case overlap across train/val/test and forbids any test geometry family from appearing in train or val under `leave_geometry_out`.
  - Feature standardization statistics (`mean`, `std`) are fit **exclusively on `train_cases`** (`prepare_tbnn_features`, `src/data/turbulence_dataset.py:341-438`), with degenerate invariant sanitization via `sanitize_standardize_std` (`std <= 1e-6 -> 1.0`, `src/data/turbulence_dataset.py:32-37`).
  - Split-conformal nonconformity scores are computed strictly on held-out `val_cases` (`src/pipelines/tbnn_runner.py:497-523`), and density-ratio weights in `estimate_likelihood_ratio_weights` (`src/physics/turbulence/conformal_uq.py:105-220`) access only unlabeled standardized invariants `(inv_cal, inv_test)` — zero test-label leakage.
- **Validation-Family Sharing Disclosure:** Under LGO (`configs/dataset/mcconkey_lgo_periodic_hills.yaml:19-22` `[code]`), `val_files` shares geometry families (`square_duct`, `parametric_bumps`, `converging_diverging_channel`) with `train_files` while being strictly disjoint from `test_files` (`periodic_hills`). Early stopping and unweighted conformal calibration therefore reflect within-family generalization, motivating weighted conformal UQ for the cross-geometry test shift.

---

## 5. Statistics

- **Paired Non-Parametric Hypothesis Testing:** Exact two-sided paired sign-flip permutation test (`_paired_permutation_p_value`, `src/pipelines/benchmark_suite.py:222-241` `[code]`) on seed-matched differences $\Delta_s = M_A(s) - M_B(s)$ across all $n = 10$ confirmatory seeds ($2^{10} = 1024$ exact sign assignments).
- **Interval Estimation & Standardized Effect Size:**
  - Two-sided 95% Student-$t$ confidence intervals (`_T_CRIT_95[9] = 2.2622`, `src/pipelines/benchmark_suite.py:212` `[code]`): $\bar{\Delta} \pm t_{0.975, n-1} s_\Delta / \sqrt{n}$.
  - Paired Cohen's effect size: $d_z = \bar{\Delta} / s_\Delta$ (`[unverified]` — computed during confirmatory analysis from `suite_summary.json` seed rows).
- **Multiplicity Control:** **Holm–Bonferroni** step-down adjustment at family-wise error rate $\alpha_{\text{FWER}} = 0.05$ across the four primary directional confirmatory tests: three superiority tests (`H1`, `H3b`, `H4`) plus one one-sided non-inferiority test (`H3a`, $H_0: \mu_\Delta > +0.005$); H2 is tested via paired TOST separately, and H5 is explicitly excluded from confirmatory FWER as exploratory *(clarified in Amendment 1)*.
- **Equivalence Testing (H2):** Two One-Sided Tests (TOST) on $\Delta_s = \text{RMSE}(\text{ResidualTBNN}_s) - \text{RMSE}(\text{LingTBNN+Wu47}_s)$ with symmetric equivalence margin $\Delta_{\text{eq}} = 0.010$ (**post-observation exploratory choice** aligned with H1 $\delta_{\min} = 0.010$, disclosed in Amendment 1), testing $H_{01}: \mu_\Delta \le -0.010$ and $H_{02}: \mu_\Delta \ge +0.010$ at $\alpha = 0.05$ each (equivalent to checking whether the 90% CI lies strictly inside $[-0.010, +0.010]$) `[literature]` (Lakens, 2017, *Social Psychological and Personality Science* 8(4), doi:10.1177/1948550617697177).
- **Platform & Determinism Lock (approved):** All confirmatory arms MUST execute on the single locked **local CUDA GPU profile** (`float32` training + `float64` physics, solver, and evaluation metrics, with `deterministic: true` in config) to keep the 10-seed × 5-arm `periodic_hills` LGO suite (`470,220` training cells `[measured]`) computationally tractable while eliminating cross-device numerical drift (`[unverified]` until confirmatory execution post-`protocol-v1`).

---

## 6. Exclusion & Failure Criteria

- **No Silent Exclusions:** Any seed run producing `NaN`/`Inf` losses, non-finite predictions, or solver divergence (`diverged=True` in `SecondaryFlowSolution`, `src/solvers/duct_secondary_rans.py:52` `[code]`) MUST be reported explicitly as a **failed arm** with its exact seed, epoch/iteration, and `termination_reason` — never silently dropped, re-seeded, or averaged over surviving seeds only.
- **Convergence Reporting:** If an *a posteriori* solver hits `max_iter` without meeting `tol` (`converged=False`), report both the convergence rate across seeds and the final normalized PDE residual `final_pde_residual` (`src/solvers/duct_secondary_rans.py:49-53` `[code]`).
- **Null & Negative Results:** Non-significant, equivalent, or degraded outcomes (including cases where a newer generation underperforms an earlier baseline) MUST be published identically to positive outcomes.

---

## 7. Threats to Validity

1. **Circularity of the Synthetic Square-Duct Benchmark:** `generate_synthetic_square_duct_case` (`src/data/turbulence_dataset.py:216-338` `[code]`) generates `b_ref` directly from a hand-crafted Pope/Wu polynomial law on a fabricated velocity gradient `grad_u` that does not solve the 3D RANS momentum PDE. It verifies code/constitutive recovery only and **never** supports physical turbulence-modeling claims.
2. **$k_{\text{RANS}} \neq k_{\text{DNS}}$ Discrepancy:** On real McConkey `duct_Re2000`, `||k_RANS - k_DNS||_2 / ||k_DNS||_2 = 0.3993` (`39.93%` rel-$L_2$ `[measured]`; `~23%` mean discrepancy cited in `[README]`). Because the vorticity source scales with $2k b_{ij}$, injecting `k_RANS` couples TKE-transport error into the *a posteriori* secondary velocity even for exact $b_{ij}$.
3. **Reduced 2D Solver (`frozen-RANS` / `semi-coupled`) vs. Full 3D RANS:** `src/solvers/duct_secondary_rans.py` and `src/solvers/implicit_diff_rans.py` (`CANONICAL_IMPLICIT_RANS_COUPLING = "semi-coupled"` `[code]` `src/solvers/implicit_diff_rans.py:36`) keep streamwise $U(y,z)$ and $(k, \varepsilon)$ frozen; full 3D `full-coupled-RANS` coupling requires OpenFOAM (`cfd-openfoam-tbnn`).
4. ***A Priori* vs. *A Posteriori* Gap:** Lower *a priori* `rmse_frobenius` on frozen $k$-$\omega$ SST inputs does not guarantee lower velocity error after nonlinear PDE coupling due to 2nd-derivative amplification of anisotropy noise and stiffness `[literature]` (Wu et al., 2019, *J. Fluid Mech.* 869, doi:10.1017/jfm.2019.205).
5. **Weighted Conformal Coverage Under Severe Shift & Spatial Correlation:** Tibshirani et al. (2019, *NeurIPS* 32) `[literature]` guarantees finite-sample coverage under exact density-ratio weights $w(x)$ and independent draws. Estimated weights from logistic regression on `[x, x^2]` (`src/physics/turbulence/conformal_uq.py:105-220` `[code]`) can suffer specification error under strong cross-geometry OOD shift (flagged by low Kish `weight_ess_ratio`), and spatially correlated CFD cells violate pointwise independence.
6. **Contraction Bias of `soft_lumley_realizable_map`:** The $C^\infty$ hard spectral map (`src/physics/turbulence/realizability.py:244-321` `[code]`) applies $\alpha(r) = \tanh(r)/r < 1$ (or $1/\sqrt{1+r^2} < 1$) for every $r > 0$, introducing a smooth radial contraction toward the isotropic state even for strictly realizable interior tensors ($r \in (0, 1]$) unless learned compensation absorbs it during end-to-end training.
7. **Reflection Parity ($O(3)$ vs. $SO(3)$):** Pope-5 invariants and basis tensors $T^{(1\dots 10)}$ are strictly $O(3)$-equivariant ($\det Q = \pm 1$), whereas in Wu-47 (`src/physics/turbulence/wu2018_invariants.py:14-17` `[code]`), `27/47` invariants are even and `20/47` are **pseudoscalars** (odd under reflections $Q \in O(3)\setminus SO(3)$ because $A_p, A_k$ use the Levi-Civita pseudotensor); all 47 remain strictly $SO(3)$-invariant.
8. **Hardware & Floating-Point Platform Dependence:** Single-seed training trajectories can differ across CUDA, CPU, and Apple MPS (`float32` only on MPS `[code]` `src/solvers/duct_secondary_rans.py:251-254`), requiring a locked platform for confirmatory comparisons.
9. **External Kaggle Dataset Dependency:** Raw CSVs (`REF.csv`, `komegasst.csv`) are hosted externally on Kaggle and are not committed to Git; upstream silent updates could alter inputs unless verified against the SHA-256 checksums recorded in `docs/DATA_CARD.md`.

---

## 8. Deviations & Amendments

All changes made after tagging `protocol-v1` MUST be logged below before interpreting affected runs.

| Date | Commit SHA | Change | Rationale | Confirmatory Impact |
| :--- | :--- | :--- | :--- | :--- |
| `2026-12-15` | `68fb4cd` (`protocol-v1.1`) | **Q3 (Editorial):** Fixed misaligned line citations `benchmark_suite.py:209 -> :212` and `tbnn_runner.py:494-518 -> :497-523`. | Corrected 2 off-by-few-lines citations in `protocol-v1`. | None (editorial only; code and values unchanged). |
| `2026-12-15` | `68fb4cd` (`protocol-v1.1`) | **Q6 (Disclosure):** Explicitly labeled H2 TOST margin $\Delta_{\text{eq}} = \pm 0.010$ as a **post-observation exploratory choice**. | Margin was aligned with H1 $\delta_{\min} = 0.010$ after observing ~`0.0158` exploratory degradation; disclosing this prevents overclaiming naive pre-specification. | None on margin value (`±0.010` preserved); clarifies interpretation prior to confirmatory execution on disjoint seeds `[1001..1010]`. |
| `2026-12-15` | `68fb4cd` (`protocol-v1.1`) | **Q7 (Statistics):** Corrected Section 5 Holm–Bonferroni family wording to distinguish superiority tests (`H1, H3b, H4`) from one-sided non-inferiority (`H3a`, $H_0: \mu_\Delta > +0.005$). | `protocol-v1` Section 5 misclassified `H3a` as a superiority test despite Section 2 defining it as non-inferiority. | Fixes statistical test specification before confirmatory execution; FWER family size (`m = 4`) unchanged. |
| `2026-12-15` | `68fb4cd` (`protocol-v1.1`) | **Q8 (H4 Tightening):** Tightened H4 primary criterion (`k_RANS`) from `rel_L2 < 1.0, corr > 0.75` to `rel_L2 < 0.75, corr > 0.80` and mandated a diagnostic `k_DNS` (`k_ref`) arm compared against the `9.29%` DNS-driven solver floor. | `rel_L2 < 1.0` vs. trivial Boussinesq (`1.0` by construction) was too weak, whereas requiring `~9.29%` under `k_RANS` is confounded by the measured `39.93%` $k_{\text{RANS}}$ vs. $k_{\text{DNS}}$ discrepancy. | Stricter pre-execution confirmatory bar for H4; executed prior to running confirmatory seeds `[1001..1010]`. |
| `2026-12-15` | `68fb4cd` (`protocol-v1.1`) | **Q9 (`uv.lock` Sync):** Regenerated `uv.lock` (`SHA-256: 2857eabba5707cabca2d8444b2a4749def5072dfdbeb1641b848cb0cc5e78913`) to include the optional `notebooks` (`jupyterlab>=4.0`) extra declared in `pyproject.toml`. | `protocol-v1` `uv.lock` omitted `notebooks`, causing `uv lock --check` drift. | None on runtime/training/CI packages (`uv export --frozen --group dev` is unchanged: `torch 2.15.0`, `numpy 2.4.6/2.5.5`, `hydra-core 1.3.8`, `pytest 9.2.0`, `ruff 0.17.6`). |
| `2026-12-16` | `f54251e` (PR #72) | **Execution Runtime Note:** Executed the 10-seed confirmatory suites (`[1001..1010]`) on `f54251e` with CUDA Graph capture + suite `split_cache` (`0.000e+00` bit-exact RMSE parity verified vs. eager on seeds `1001`/`1002`). Results published in `docs/CONFIRMATORY_REPORT_v1_1.md`. | Eliminated CPU kernel-dispatch bottleneck without altering model math, seeds, datasets, or hyperparameters. | Zero numerical deviation (`diff = 0.000e+00`); all 4 frozen artifact SHA-256 checksums unchanged. |
