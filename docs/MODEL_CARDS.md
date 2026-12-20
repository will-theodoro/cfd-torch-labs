# Model Cards — `cfd-torch-labs` Turbulence Closures & PINNs

- **Version:** `1.0.0`
- **Date:** `2026-12-15`
- **Authors:** Wiliam Teodoro Silva (`CITATION.cff`) `[code]`
- **Framework:** Structured following Mitchell et al. (2019), *"Model Cards for Model Reporting"*, *ACM FAT\* 2019*, doi:`10.1145/3287560.3287596` `[literature]`.
- **Scope:** Covers every production turbulence closure registered in `MODEL_REGISTRY` (`src/core/registry.py:47` `[code]`) plus the Track 1 Navier–Stokes PINN architecture (`CFDNet`, `src/models/pinn/cfd_net.py:52` `[code]`).

### Provenance Legend
- `[code]` — verified directly from repository source/config files (`path:line`).
- `[measured]` — measured directly in the local environment via an explicit command.
- `[README]` — reported in root `README.md` from prior exploratory local runs (classified as exploratory per `docs/PROTOCOL.md`).
- `[literature]` — external peer-reviewed source.
- `[unverified]` — external runtime parity or confirmatory 10-seed evaluation pending execution.

---

## Shared Ethical, Safety & Responsible Engineering Considerations

1. **No Safety-Critical Certification Without Full 3D Coupled Validation:** None of the models below are certified for aerospace, turbomachinery, biomedical, nuclear, or industrial safety-critical design. All *a posteriori* results in `cfd-torch-labs` are restricted to a 2D cross-sectional square-duct solver (`frozen-RANS` or `semi-coupled` regimes); full 3D `full-coupled-RANS` validation with experimental uncertainty bounds is mandatory before any engineering deployment.
2. **Non-Physical Synthetic Harness Disclosure:** Models trained on `configs/dataset/duct_synthetic.yaml` (`generate_synthetic_square_duct_case`) verify constitutive recovery, realizability, UQ calibration, and solver coupling mechanics only. Presenting synthetic-case metrics as physical turbulence-modeling evidence is an out-of-scope misuse.
3. **Exploratory vs. Confirmatory Separation:** All published McConkey DNS/LES metrics prior to confirmatory execution on disjoint seeds `[1001..1010]` are strictly **exploratory / post hoc** (`docs/PROTOCOL.md`).
4. **Physical Frame-Indifference Boundary:** All registered turbulence closures satisfy static $O(3)$ (with `pope5`) or $SO(3)$ (with `wu47`) equivariance, **not** time-dependent material objectivity $Q(t)$, because the mean rotation-rate tensor $R$ is non-objective without a frame-rotation term $\Omega^{\text{frame}}$.
5. **Dual Licensing & Data Attribution:** Repository code and exported model weights trained on synthetic data are MIT-licensed; models trained on the McConkey et al. (2021/2024) curated Kaggle dataset inherit CC BY 4.0 attribution obligations (`docs/DATA_CARD.md`).

---

## Model Card: `boussinesq`

- **Class & Source:** `BoussinesqBaseline` (`src/models/turbulence/base.py:127` `[code]`) — **Gen 0** historical linear eddy-viscosity baseline.
- **Parameters (`[measured]`):** `0` trainable parameters (`pope5` / `wu47` invariants ignored; fixed $g^{(1)} = -C_\mu = -0.09$, $g^{(2\dots 10)} = 0$).
- **Symmetry & Realizability:** Static $O(3)$ equivariant ($\det Q = \pm 1$); default `realizability_mode="none"` (supports `"project"` / `"hard_spectral"`).
- **Export / ABI:** TorchScript + JSON ABI v1.1 (`scripts/openfoam/export_tbnn_openfoam.py:136-217` `[code]`).
- **Intended Use:**
  - Reference zero-parameter linear baseline ($b = -C_\mu (k/\varepsilon) S$) to quantify accuracy gains of nonlinear closures across `leave_re_out` and `leave_geometry_out` suites.
  - Analytical sanity check verifying exact $V = W = 0$ secondary flow in the 2D square-duct solver (`src/solvers/duct_secondary_rans.py`).
- **Out-of-Scope Uses:**
  - Predicting Prandtl's second-kind secondary flows, strong streamline curvature, swirl, or massive flow separation where normal-stress anisotropy ($b_{22} - b_{33} \neq 0$) dominates.
  - Serving as an exact substitute for $k$-$\omega$ SST `nut_rans` (which applies a shear-stress limiter; compare against both `Exact Boussinesq` and `SST nut_rans`).
- **Model-Specific Limitations:**
  - Structurally incapable of producing normal-stress differences in unidirectional duct shear ($b_{22} - b_{33} \equiv 0$, yielding `100%` secondary-flow rel-$L_2$ error on `duct_Re2000` `[README]`).
  - Can violate Lumley realizability at extreme strain rates ($\|\hat{S}\|_F \gg 1$) when `realizability_mode="none"`.
- **Verification Gates:** `tests/physics/test_realizability.py`, `tests/solvers/test_aposteriori_solver.py`.
- **Reproduction Command:**
  ```bash
  uv run python run.py --method tbnn --config configs/turbulence/gen0_baselines/boussinesq_duct_synthetic.yaml
  ```

---

## Model Card: `ling_tbnn`

- **Class & Source:** `LingTBNN` (`src/models/turbulence/ling2016.py:12` `[code]`) — **Gen 1** faithful Ling, Kurzawski & Templeton (2016) Tensor Basis Neural Network.
- **Parameters (`[measured]`):** `7,000` (`pope5` default) / `8,260` (`wu47` ablation) at default `hidden_dim=30, num_layers=8` with `LeakyReLU`.
- **Symmetry & Realizability:** Static $O(3)$ equivariant with `pope5`; $SO(3)$ equivariant with `wu47` (`27` even / `20` odd pseudoscalars under $O(3)\setminus SO(3)$, `src/physics/turbulence/wu2018_invariants.py:14-17` `[code]`). Default `realizability_mode="none"` (*Baseline Exception*).
- **Export / ABI:** TorchScript + JSON ABI v1.1 (`scripts/openfoam/export_tbnn_openfoam.py:136-217` `[code]`).
- **Intended Use:**
  - Historically faithful Gen 1 benchmark (8×30 `LeakyReLU`, Pope-5 invariants, pure-MSE loss $\lambda_{\text{real}} = 0$) and controlled representation ablation (`pope5` vs. `wu47`) in LGO/LRO suites (`H1`, `H2` in `docs/PROTOCOL.md`).
  - Lightweight baseline for OpenFOAM-11 / Rust C-ABI deployment parity testing.
- **Out-of-Scope Uses:**
  - Safety-critical or hard-realizability-required coupled RANS without post-projection (`project_realizable`) or `realizability_mode="hard_spectral"`.
  - Epistemic/aleatoric uncertainty estimation (point estimator only; use `ensemble_tbnn`).
- **Model-Specific Limitations:**
  - **No built-in realizability guarantee by default** (*Baseline Exception* preserves Ling 2016): raw outputs can exit the Lumley triangle before post-projection.
  - **Pope-5 information ceiling:** With `pope5` alone, misses pressure-gradient ($A_p$) and TKE-gradient ($A_k$) physics; exploratory LGO on `periodic_hills` shows `0.2267` (`pope5`) vs. `0.1984` (`wu47`) RMSE (`[README]`).
  - **Non-identifiable raw coefficients:** Because the 10 Pope basis tensors have pointwise rank 5, raw $g^{(n)}$ magnitudes are non-unique and must be diagnosed via weighted norms $\mathrm{RMS}(\|g^{(n)} T^{(n)}\|_F)$.
- **Verification Gates:** `tests/physics/test_pope_basis.py`, `tests/physics/test_realizability.py`, `tests/integration/test_tbnn_pipeline.py`.
- **Reproduction Command:**
  ```bash
  uv run python run.py --method tbnn --config configs/turbulence/gen1_ling2016/ling2016_duct_synthetic.yaml
  ```

---

## Model Card: `residual_tbnn`

- **Class & Source:** `ResidualTBNN` (`src/models/turbulence/wu2018_residual.py:28` `[code]`) — **Gen 2a** deep residual TBNN with optional Wu-47 invariants and realizability regularization.
- **Parameters (`[measured]`):** `34,954` (`pope5`) / `37,642` (`wu47`) at default `hidden_dim=64, num_blocks=4`.
- **Symmetry & Realizability:** Static $O(3)$ (`pope5`) or $SO(3)$ (`wu47`); default `realizability_mode="none"` (supports `"project"` and $C^\infty$ `"hard_spectral"`).
- **Export / ABI:** TorchScript + JSON ABI v1.1 (`scripts/openfoam/export_tbnn_openfoam.py:136-217` `[code]`).
- **Intended Use:**
  - Higher-capacity deterministic closure testing architectural depth/skip-connections vs. `ling_tbnn` (`H2` in `docs/PROTOCOL.md`) and differentiable realizability loss $\mathcal{L}_{\text{real}}$.
  - Fast single-network deterministic inference in `cfd-kernels-rs` / `cfd-openfoam-tbnn`.
- **Out-of-Scope Uses:**
  - Predictive uncertainty quantification (point estimator only).
  - Unregularized extrapolation to unseen separated geometries without validation early stopping.
- **Model-Specific Limitations:**
  - **Capacity-induced OOD shift sensitivity:** ~4.5× larger than `ling_tbnn` (`37.6k` vs. `8.3k` on `wu47`); exploratory 5-seed LGO on unseen `periodic_hills` degraded mean RMSE relative to compact `ling_tbnn` (`0.2142` vs. `0.1984` `[README]`), motivating confirmatory TOST `H2`.
  - **Explicit-source conditioning:** Does not enforce $\nu_t^{\text{eff}} \ge 0$ or exact orthogonality $\langle b^\perp, S \rangle_F = 0$ by construction (unlike `wu2019_optimal_nut`).
  - **Soft vs. hard realizability:** Training with $\mathcal{L}_{\text{real}}$ reduces but does not mathematically eliminate extreme OOD violations unless `realizability_mode="hard_spectral"` or post-projection is enabled.
- **Verification Gates:** `tests/models/test_models.py`, `tests/physics/test_realizability.py`, `tests/physics/test_wu2018_and_uq.py`.
- **Reproduction Command:**
  ```bash
  uv run python run.py --method tbnn --config configs/turbulence/gen2_wu2018_2019_uq/residual_tbnn_realizable_synthetic.yaml
  ```

---

## Model Card: `wu2019_optimal_nut`

- **Class & Source:** `Wu2019OptimalNutTBNN` (`src/models/turbulence/wu2019_optimal_nut.py:26` `[code]`) — **Gen 2b** dual-head Wu et al. (2019) optimal eddy-viscosity ($\nu_t^* \ge 0$) + orthogonal nonlinear anisotropy ($b^\perp \perp S$) closure.
- **Parameters (`[measured]`):** `37,642` (`wu47` default) / `34,954` (`pope5`) at default `hidden_dim=64, num_blocks=4`.
- **Symmetry & Realizability:** $SO(3)$ (`wu47`) or static $O(3)$ (`pope5`); default `realizability_mode="none"` (supports `"project"` / `"hard_spectral"`).
- **Export / ABI:** TorchScript + JSON `state_dict` exported (`scripts/openfoam/export_tbnn_openfoam.py:181-213` `[code]`); external C++/Rust dual-head Gram–Schmidt dispatch `[unverified]`.
- **Intended Use:**
  - Conditioning-aware RANS closure design separating diffusive implicit viscosity ($\nu_t^{\text{eff}} \ge 0$) from orthogonal explicit forcing ($\langle b^\perp, S \rangle_F < 10^{-12}$ in `float64`) per Wu et al. (2019).
  - Mechanistic conditioning diagnostics (`H5` exploratory in `docs/PROTOCOL.md`).
- **Out-of-Scope Uses:**
  - Claiming unbiased primary-metric superiority on `b_opt_lin_rmse` against models not trained with `lambda_nut_star` (explicitly guarded in `docs/PROTOCOL.md` `H5`).
  - Production zero-LibTorch Rust/OpenFOAM execution until dual-head Gram–Schmidt parity is verified in `cfd-kernels-rs` (`[unverified]`).
- **Model-Specific Limitations:**
  - **Loss-alignment confounder:** Explicitly supervises $\nu_t^*$ via `lambda_nut_star`, improving `b_opt_lin_rmse` (`0.0567` vs. `0.0712` `[README]`) without necessarily reducing total Frobenius RMSE on OOD `periodic_hills` (`0.2159` `[README]`).
  - **Non-negative viscosity clamp:** Enforcing $\nu_t^{\text{eff}} \ge 0$ prevents anti-diffusive solver blowups at the cost of disallowing localized negative eddy-viscosity backscatter.
- **Verification Gates:** `tests/physics/test_wu2019_and_multigeometry.py` (`float64` orthogonality `< 1e-12`, $\nu_t^{\text{eff}} \ge 0$).
- **Reproduction Command:**
  ```bash
  uv run python run.py --method tbnn dataset=duct_synthetic features=wu2018_wu47 model=wu2019_optimal_nut training.epochs=60
  ```
  *(Real McConkey LGO config: `configs/turbulence/gen2_wu2018_2019_uq/wu2019_optimal_nut_mcconkey_lgo_hills.yaml`.)*

---

## Model Card: `heteroscedastic_tbnn`

- **Class & Source:** `HeteroscedasticTBNN` (`src/models/turbulence/uq_ensemble.py:31` `[code]`) — **Gen 2** single-member probabilistic TBNN predicting mean basis coefficients plus per-component log-variance under $\beta$-NLL (Seitzer et al., 2022).
- **Parameters (`[measured]`):** `35,019` (`pope5`) / `37,707` (`wu47`) at default `hidden_dim=64, num_blocks=4`.
- **Symmetry & Realizability:** Static $O(3)$ (`pope5`) or $SO(3)$ (`wu47`); default `realizability_mode="none"` (supports `"project"` / `"hard_spectral"`).
- **Export / ABI:** TorchScript + JSON ABI v1.1 (`min_log_var`/`max_log_var` serialized, `scripts/openfoam/export_tbnn_openfoam.py:186-211` `[code]`).
- **Intended Use:**
  - Building block for `DeepEnsembleTBNN` and standalone aleatoric uncertainty ablation over the 5 independent components $(b_{11}, b_{22}, b_{12}, b_{13}, b_{23})$ of $\mathrm{Sym}_0(\mathbb{R}^3)$.
- **Out-of-Scope Uses:**
  - Standalone out-of-distribution (OOD) epistemic uncertainty quantification (a single deterministic weight vector cannot capture model-form uncertainty under geometry shift).
  - Uncalibrated 95% confidence intervals under heavy-tailed cross-geometry shift.
- **Model-Specific Limitations:**
  - **No epistemic variance:** Captures aleatoric noise only; can be overconfident far from the training support.
  - **Variance clamping bounds:** `log_var` is clamped to `[min_log_var, max_log_var]` for numerical stability, which bounds maximum expressible aleatoric spread.
  - **Componentwise Gaussian assumption:** Models diagonal 5-DoF variances rather than full $5 \times 5$ anisotropy covariance.
- **Verification Gates:** `tests/physics/test_wu2018_and_uq.py`, `tests/models/test_models.py`.
- **Reproduction Command:**
  ```bash
  uv run python run.py --method tbnn dataset=duct_synthetic features=wu2018_wu47 model.name=heteroscedastic_tbnn training.epochs=30
  ```

---

## Model Card: `ensemble_tbnn`

- **Class & Source:** `DeepEnsembleTBNN` (`src/models/turbulence/uq_ensemble.py:156` `[code]`) — **Gen 2c** bootstrapped Deep Ensemble ($M = 5$ `HeteroscedasticTBNN` members) with aleatoric + epistemic variance decomposition and 5-DoF split-conformal / weighted-conformal UQ.
- **Parameters (`[measured]`):** `175,095` (`pope5`) / `188,535` (`wu47`) at default `ensemble_size=5, hidden_dim=64, num_blocks=4`.
- **Symmetry & Realizability:** Static $O(3)$ (`pope5`) or $SO(3)$ (`wu47`); default `realizability_mode="none"` propagated to members (supports `"project"` / `"hard_spectral"`).
- **Export / ABI:** TorchScript + JSON ABI v1.1 (`scripts/openfoam/export_tbnn_openfoam.py:188-211` `[code]`), natively supported in `cfd-kernels-rs` and `cfd-openfoam-tbnn`.
- **Intended Use:**
  - Primary accuracy + calibrated uncertainty closure across Leave-Re-Out (`duct_Re2000`) and Leave-Geometry-Out (`periodic_hills`) benchmarks (`H3`, `H4` in `docs/PROTOCOL.md`).
  - Zero-LibTorch OpenFOAM-11 deployment exporting both mean anisotropy $b_{ij}$ and predictive uncertainty bounds.
- **Out-of-Scope Uses:**
  - Claiming distribution-free finite-sample coverage guarantees under arbitrary unmodeled cross-geometry shift (exchangeability is violated across geometries; density-ratio weighting in `conformal_uq.py` mitigates but does not mathematically eliminate specification error).
  - Ultra-low-latency inner-loop evaluation where $5\times$ forward cost is prohibitive without profiling.
- **Model-Specific Limitations:**
  - **~5× compute & memory footprint** relative to a single `ResidualTBNN` (`188.5k` vs. `37.6k` params; still `< 30 MiB` CUDA VRAM on `48×48` duct `[measured]` in `README.md`).
  - **Heavy-tailed OOD raw undercoverage:** Raw Gaussian 95% intervals drop to `83.0%` (`ECE = 0.081`) on unseen `periodic_hills`, requiring held-out `Val` split-conformal / Tibshirani weighted conformal calibration (`[README]`).
  - **Spatial correlation & TKE coupling:** CFD cells are spatially correlated (violating i.i.d. conformal assumptions), and *a posteriori* square-duct velocity error (`66.92%` rel-$L_2$ `[README]`) remains bounded by the `39.93%` $k_{\text{RANS}}$ vs. $k_{\text{DNS}}$ discrepancy (`docs/DATA_CARD.md`).
- **Verification Gates:** `tests/physics/test_wu2018_and_uq.py`, `tests/integration/test_tbnn_pipeline.py` (incl. CUDA VRAM zero-leak guard), `tests/integration/test_kaggle_and_openfoam.py`.
- **Reproduction Command:**
  ```bash
  uv run python run.py --method tbnn --config configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_synthetic.yaml
  ```
  *(Real McConkey duct DNS config: `configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_mcconkey_duct.yaml`.)*

---

## Model Card: `implicit_rans_tbnn`

- **Class & Source:** `ImplicitRansTBNN` (`src/models/turbulence/gen5_implicit_rans.py:10` `[code]`) — **Gen 5** differentiable solver-in-the-loop closure combining `ResidualTBNN` weights with $C^\infty$ hard spectral Lumley realizability (`soft_lumley_realizable_map`) and $O(1)$-VRAM implicit fixed-point adjoint differentiation (`src/solvers/implicit_diff_rans.py`).
- **Parameters (`[measured]`):** `34,954` (`pope5`) / `37,642` (`wu47`) at default `hidden_dim=64, num_blocks=4`.
- **Symmetry & Realizability:** Static $O(3)$ (`pope5`) or $SO(3)$ (`wu47`); default `realizability_mode="hard_spectral"` ($C^\infty$ `soft_lumley_realizable_map`, `0%` violations even at $\|b\|_F \sim 10^3$, `gradcheck`-verified at 1C/2C/3C degenerate states).
- **Export / ABI:** Shares `ResidualTBNN` `state_dict` for TorchScript + JSON export; note `OpenFOAMTBNNWrapper` applies `project_realizable` rather than `soft_lumley_realizable_map` (`scripts/openfoam/export_tbnn_openfoam.py:118-119` `[code]`), so external Rust/C++ `"hard_spectral"` parity is `[unverified]`.
- **Intended Use:**
  - Model-consistent (*a posteriori* velocity-loss) training on the 2D `semi-coupled` square-duct RANS solver (`H4` in `docs/PROTOCOL.md`) without unrolling thousands of solver iterations in VRAM.
  - Research into closing the *a priori* vs. *a posteriori* gap via implicit differentiation.
- **Out-of-Scope Uses:**
  - Full 3D coupled momentum + $(k, \varepsilon/\omega)$ adjoint training (the implicit solver keeps streamwise $U$ and $(k, \varepsilon)$ frozen in `semi-coupled` mode).
  - Direct drop-in `"hard_spectral"` deployment in `cfd-openfoam-tbnn` without accounting for the `project_realizable` vs. `soft_lumley_realizable_map` export difference.
- **Model-Specific Limitations:**
  - **Radial contraction bias:** `soft_lumley_realizable_map` applies $\alpha(r) = \tanh(r)/r < 1$ (or $1/\sqrt{1+r^2} < 1$) for all $r > 0$, contracting interior realizable tensors slightly toward isotropy unless absorbed during end-to-end training (`docs/PROTOCOL.md` Threat #6).
  - **Adjoint accuracy tied to fixed-point convergence:** Discrete adjoint gradient accuracy depends on both forward solver convergence and adjoint linear-system tolerance (independent FD check on a `21×21` variable-$\nu_t$ test showed `1.4e-4` relative error at $\varepsilon = 10^{-5}$). Non-converged forward solves invalidate the Implicit Function Theorem assumptions.
  - **Uniform-grid differentiable solver scope:** The current implicit adjoint targets the uniform 2D duct solver; stretched 3D meshes require external OpenFOAM coupling.
- **Verification Gates:** `tests/physics/test_realizability.py` (`gradcheck` at 1C/2C/3C), `tests/solvers/test_aposteriori_solver.py`, `tests/models/test_models.py`.
- **Reproduction Command:**
  ```bash
  uv run python run.py --method tbnn --config configs/turbulence/gen5_differentiable/implicit_rans_duct_synthetic.yaml
  ```

---

## Model Card: `sparta_closure`

- **Class & Source:** `SpaRTAClosure` (`src/models/turbulence/sparta2020.py:217` `[code]`) — **Phase 2** Schmelzer, Dwight & Cinnella (2020) sparse symbolic turbulence closure discovered via Sequentially Thresholded Least Squares (`stlsq_solve`) over a bounded polynomial library of Pope (1975) scalar invariants, paired with a $k$-corrective frozen-RANS transport residual $R_k = 2 k \omega \, r_k(I)$ (`src/physics/turbulence/frozen_rans.py` `[code]`).
- **Parameters (`[measured]`):** `0` neural-network weights; discovered closures typically retain `6`–`17` active symbolic anisotropy terms and `4`–`6` $R_k$ terms (`scripts/turbulence/discover_sparta_lgo.py` `[code]`).
- **Symmetry & Realizability:** Static $O(3)$ (`pope5`, `< 1e-11` in `float64`); default `realizability_mode="none"` (supports `"project"` and `"hard_spectral"`); degenerate invariant columns (`col_rms < 1e-5`, e.g. $I_3, I_4 \equiv 0$ in 2D/unidirectional RANS) are permanently masked out during STLSQ.
- **Export / ABI:** Compact JSON ABI v1.1 (`model_name: "sparta_closure"`, `export_sparta_json`) and zero-dependency C++17 inline header (`export_cpp_header`), verified end-to-end in `cfd-openfoam-tbnn` (`tbnnNonlinearSST`, `4.97 ms/iter` single-thread on 14,751 cells).
- **Intended Use:**
  - Interpretable, low-latency explicit algebraic Reynolds-stress closures (EARSM) for 3D `full-coupled-RANS` deployment in OpenFOAM.
  - Addressing the ~40% $k_{\text{SST}}$ deficit via dissipation-bounded implicit $R_k$ injection ($\beta^*_{\text{eff}} = \max(\beta^* - 2 r_k, 0.3 \beta^*) > 0$).
- **Out-of-Scope Uses:**
  - Applying $R_k$ blindly on severely out-of-distribution separated shear layers where held-out $R^2(r_k) < 0$ (can extrapolate negative $r_k$ and dampen TKE; validate $R^2(r_k) > 0$ before enabling `injectRk`).
  - Predictive uncertainty quantification (deterministic symbolic model).
- **Model-Specific Limitations:**
  - **Collinearity in pure shear:** In unidirectional duct RANS ($I_1 = -I_2$, $T^{(3)} = -T^{(4)}$), quadratic terms in $(I_1, I_2)$ remain collinear without ridge regularization (`ridge_alpha >= 1e-2`).
  - **OOD $R_k$ extrapolation:** In 100% unseen `periodic_hills_lgo`, the 6-term symbolic anisotropy alone (`sparta_b_only`) cut OpenFOAM reattachment error by `-70.6%` ($x_r/H: 6.676 \to 5.271$ vs. DNS `4.684`), whereas $R_k$ had negative OOD $R^2(r_k)$ and required `injectRk=false`; on `square_duct_re2000` ($R^2(r_k) = +0.258$), `sparta_b_rk` broke the TKE ceiling (`k_relL2: 0.3862 -> 0.3630`), cut $U_x$ error by `-28.7%`, and cut secondary-flow error to `VW_relL2 = 0.6445`.
- **Verification Gates:** `tests/models/test_sparta2020.py` (`float64` exact synthetic support/coefficient recovery `< 1e-10`, $SO(3)$ equivariance `< 1e-11`, positivity-preserving $R_k$ bounds, JSON/C++ export roundtrip).
- **Reproduction Command:**
  ```bash
  uv run python scripts/turbulence/discover_sparta_lgo.py
  ```

---

## Model Card: `CFDNet` (Track 1 — 2D Navier–Stokes PINN)

- **Class & Source:** `CFDNet` (`src/models/pinn/cfd_net.py:52` `[code]`) — Track 1 Physics-Informed Neural Network (`mlp`, Wang et al. 2021 `modified_mlp`, optional Tancik et al. 2020 Fourier features; `primitive` $(u, v, p)$ and exact divergence-free `streamfunction` $(\psi, p)$ formulations).
- **Parameters (`[measured]`):** `13,251` (`~13.3k` for `configs/pinn/cavity_re100_primitive.yaml`, Modified MLP with `Tanh` smooth activations `[code]`).
- **Symmetry & Physics:** Continuous smooth (`Tanh` / `SiLU`, never `ReLU`) for 2nd/3rd-order autograd PDE residuals; `streamfunction` enforces $\nabla \cdot \mathbf{u} \equiv 0$ identically by construction.
- **Export / ABI:** Automatic ParaView `.vtk` structured-grid field export (`src/utils/visualization.py` `[code]`).
- **Intended Use:**
  - 2D steady incompressible laminar Navier–Stokes benchmarks verified via analytical Kovasznay (1948) MMS (`float64` `< 1e-11`) and validated against Ghia, Ghia & Shin (1982) lid-driven cavity (`Re = 100`: `1.07%` $u$ / `2.96%` $v$ rel-$L_2$ `[README]`).
  - Pedagogical and algorithmic study of PINN gradient pathologies (`primitive` vs. `streamfunction`, Adam → L-BFGS `strong_wolfe`).
- **Out-of-Scope Uses:**
  - High-Reynolds turbulent flows, unsteady 3D geometries, or replacing finite-volume CFD solvers for engineering production meshes.
  - Non-smooth activations (`ReLU`), which produce identically zero second derivatives and invalidate viscous Laplacian residuals.
- **Model-Specific Limitations:**
  - **Higher-order autograd VRAM & wall-time cost:** 2nd/3rd-order autograd uses `~475 MiB` VRAM for `13.3k` params on `cavity_re100_primitive` (`[measured]` in `README.md`) and scales poorly to 3D turbulent PDEs.
  - **High-$Re$ stiffness:** Convergence degrades sharply as $Re$ increases (`Re = 400` requires Fourier features / curriculum tuning and longer L-BFGS budgets).
  - **Corner singularities:** Lid-driven cavity top corners have discontinuous velocity BCs, producing localized PDE residual spikes near $(0, 1)$ and $(1, 1)$.
- **Verification Gates:** `tests/physics/test_physics_mms.py` (Kovasznay `float64` `< 1e-11`), `tests/integration/test_pipeline_smoke.py`.
- **Reproduction Command:**
  ```bash
  uv run python run.py --method pinn --config configs/pinn/cavity_re100_primitive.yaml
  ```
