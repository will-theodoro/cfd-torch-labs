# Data Card — `cfd-torch-labs` Turbulence Closure Datasets

- **Version:** `0.1.0-draft`
- **Date:** `2026-12-14`
- **Reference Commit SHA:** `398119671f40282412bc7a6405339af1ad65fe1e` (`develop`) `[measured]` (`git rev-parse HEAD`)
- **Authors:** Wiliam Teodoro Silva (`CITATION.cff`) `[code]`
- **Status:** `status: draft` *(structured following Gebru et al., 2021, *Commun. ACM* 64(12), doi:10.1145/3458723 `[literature]`)*

### Provenance Legend
- `[code]` — verified directly from repository source/config files (`path:line`).
- `[measured]` — measured directly in the local environment via an explicit command.
- `[README]` — reported in the root `README.md`.
- `[literature]` — external peer-reviewed source (authors, year, journal/DOI).
- `[unverified]` — not independently verified locally.

---

## Part A — Real DNS/LES Turbulence Dataset: McConkey et al. (2021 / 2024)

### 1. Identification & Provenance
- **Dataset Name:** Curated Dataset for Data-Driven Turbulence Modelling (`ryleymcconkey/ml-turbulence-dataset`, Kaggle) `[code]` (`scripts/data/prepare_mcconkey_all.py:4`).
- **Primary Literature Citations (`[literature]`):**
  - R. McConkey, E. Yee, and F.-S. Lien (2021), *"A curated dataset for data-driven turbulence modelling"*, *Scientific Data*, 8, 255, doi:`10.1038/s41597-021-01034-2`.
  - R. McConkey, N. Kalia, E. Yee, and F.-S. Lien (2024), *"Realizability-informed machine learning for turbulence anisotropy mappings"* (`arXiv:2406.11603`, curated Kaggle extension adding `flat_plate` cases, cited in `scripts/data/prepare_mcconkey_all.py:64-65` `[code]`).
  - Square-duct DNS reference origin: A. Pinelli, M. Uhlmann, A. Sekimoto, and G. Kawahara (2010), *J. Fluid Mech.* 644, 107–122, doi:`10.1017/S0022112009992242` `[literature]`.
- **License & Legal Distinction:**
  - **Dataset (`REF.csv`, `komegasst.csv`):** **CC BY 4.0** (`scripts/data/prepare_mcconkey_all.py:4` `[code]`). Data files are never committed to this Git repository.
  - **Repository Code (`cfd-torch-labs`):** **MIT License** (`CITATION.cff:10` `[code]`).

### 2. Local Raw File Integrity (SHA-256 Checksums)

Reproducible verification command (cross-platform Python):
```bash
uv run python -c "import hashlib; from pathlib import Path; [print(p, Path(p).stat().st_size, hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in ('data/raw/mcconkey/REF.csv', 'data/raw/mcconkey/komegasst.csv')]"
```

| File | Size (bytes) | SHA-256 Digest | Provenance |
| :--- | :---: | :--- | :--- |
| `data/raw/mcconkey/REF.csv` | `284,246,496` | `4dc2a7ac5a4b947b9d76be69670e142e711a577c895394dd169ab5c221758d16` | `[measured]` |
| `data/raw/mcconkey/komegasst.csv` | `600,283,319` | `b174403f089e98f6afafea125074993e1f4f219b9461046a6da62342d8bed790` | `[measured]` |

### 3. Flow Families, Case Counts & 2021 Paper vs. 2024 Kaggle Divergence

**Important release divergence (`[code]` `scripts/data/prepare_mcconkey_all.py:60-65`):** The original 2021 *Scientific Data* article documented **29 cases across 5 flow families**, whereas the curated Kaggle CSV release bundles **38 cases across 6 flow families**, adding 9 zero-pressure-gradient `flat_plate` (`fp_*`) cases used in McConkey et al. (2024).

| Flow Family (`geometry`) | Cases (`REF.csv`) | Raw Rows (`REF.csv`) | Processed Cells (`.npz`) | Case Identifiers | Provenance |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `square_duct` | `16` | `147,456` | `147,456` (`9,216` each) | `squareDuctAve_Re_1100` … `_3500` | `[measured]` |
| `periodic_hills` | `5` | `73,755` | `73,755` (`14,751` each) | `case_0p5`, `0p8`, `1p0`, `1p2`, `1p5` | `[measured]` |
| `parametric_bumps` | `5` | `360,500` | `360,500` (`72,100` each) | `h20`, `h26`, `h31`, `h38`, `h42` | `[measured]` |
| `converging_diverging_channel` | `2` | `282,450` | `282,239` (`211` non-finite rows dropped) | `convdiv12600` (`98,647`), `convdiv20580` (`183,592`) | `[measured]` |
| `curved_backward_facing_step` | `1` | `37,093` | `37,093` | `cbfs13700` | `[measured]` |
| `flat_plate` *(Kaggle 2024 ext.)* | `9` | `1,558` | `1,558` (`141`–`190` each) | `fp_1000` … `fp_4060` | `[measured]` |
| **Total** | **`38`** | **`902,812`** | **`902,601`** | 6 families (`29` in 2021 + `9` in 2024) | `[measured]` |

### 4. Tensor Conventions & Preprocessing Transformations

- **Velocity Gradient Convention (`[code]`):** `grad_u[..., i, j] = dU_i / dx_j` (Pope/Ling convention; `src/data/turbulence_dataset.py:46`). OpenFOAM `fvc::grad(U)` stores the transpose `dU_j / dx_i` and MUST be transposed at I/O boundaries via `from_openfoam_grad` (`src/physics/turbulence/kinematics.py:17-19` `[code]`). In `configs/dataset/mcconkey_*.yaml`, `openfoam_grad: false` because `prepare_mcconkey_all.py` writes `grad_u` in row-major `gradU_ij` order `[code]`.
- **Preprocessing in `scripts/data/prepare_mcconkey_all.py` (`[code]`):**
  1. Verifies row-by-row `Case` alignment between `komegasst.csv` and `REF.csv` (`lines 185-190`).
  2. Floors positive scalars (`k`, `epsilon`, `omega`, `k_ref` at `1e-12`; `nut_rans`, `wall_dist` at `0.0`; `lines 230-262`).
  3. Symmetrizes `b_ref` and explicitly removes residual trace so $\operatorname{tr}(b_{\text{ref}}) = 0$ in `float64` (`lines 233-236`).
  4. Drops rows with any non-finite `grad_u`, `b_ref`, `u_mean`, `k`, `epsilon`, `grad_p`, or `grad_k` (`lines 267-284`; removes `211` rows in `converging_diverging_channel` `[measured]`).
  5. For `square_duct`, sorts cells lexicographically by rounded `(y, z)` coordinates and stores `grid_shape = (96, 96)` (`lines 98-108, 290-296`).

### 5. Known Physical & Numerical Pitfalls
1. **$k_{\text{RANS}}$ vs. $k_{\text{DNS}}$ (`k` vs. `k_ref`):** On `duct_Re2000.npz`, the relative $L_2$ discrepancy between baseline $k$-$\omega$ SST `k` and DNS `k_ref` is `39.93%` (`[measured]`, `||k_RANS - k_DNS||_2 / ||k_DNS||_2 = 0.3993`). Training targets are dimensionless $b_{\text{ref}}$, but reconstructing Reynolds stresses $\tau_{ij} = 2k(b_{ij} + \frac{1}{3}\delta_{ij})$ or vorticity sources with `k_RANS` inherits this TKE error.
2. **$\varepsilon$ Reconstruction in `prepare_mcconkey_duct.py`:** When `epsilon` is absent in `.npy`/single-CSV inputs, `scripts/data/prepare_mcconkey_duct.py:143-144,274-275` `[code]` reconstructs $\varepsilon = \beta^* k \omega$ with $\beta^* = C_\mu = 0.09$. In `komegasst.csv`, `prepare_mcconkey_all.py:173` `[code]` reads the `komegasst_epsilon` column directly.
3. **`nut_rans` vs. Exact $C_\mu = 0.09$ Boussinesq:** $k$-$\omega$ SST includes a shear-stress limiter so its actual eddy viscosity field `nut_rans` differs locally from $C_\mu k^2 / \varepsilon$. `src/physics/turbulence/kinematics.py:101-134` `[code]` provides both `compute_boussinesq_anisotropy` ($C_\mu = 0.09$) and `compute_rans_eddy_viscosity_anisotropy` (`nut_rans`) so benchmarks compare against both baselines.
4. **Wall-Stretched Square-Duct Mesh:** `duct_Re2000.npz` is a non-uniform $96\times 96$ grid with $\Delta y_{\min} = 3.058\times 10^{-3}$, $\Delta y_{\max} = 2.491\times 10^{-2}$, and stretching ratio **`8.147`** (`8.15:1` `[measured]`). Uniform-grid finite differences are invalid on this mesh; use the stretched-grid operators in `src/solvers/duct_secondary_rans.py` (`solve_duct_secondary_flow_stretched` `[code]`).

### 6. Standard Physical Splits & Out-of-Scope Uses
- **Defined Splits (`[code]`):**
  - `configs/dataset/mcconkey_duct.yaml` (Leave-Re-Out: `46,080` train / `9,216` val / `9,216` test `[measured]`).
  - `configs/dataset/mcconkey_lgo_periodic_hills.yaml` (Leave-Geometry-Out: `470,220` train / `264,908` val / `73,755` test `[measured]`).
  - `configs/dataset/mcconkey_lgo_cbfs.yaml` (Leave-Geometry-Out: `492,131` train / `279,659` val / `37,093` test `[measured]`).
- **Out-of-Scope Uses:**
  - Random cell-level train/test splits within a flow case (prohibited by `validate_physical_split` `[code]` `src/data/turbulence_dataset.py:67-109`).
  - Compressible, supersonic, multiphase, buoyant, or rotating-frame ($Q(t)$) flows without frame-rotation coupling $R + \Omega^{\text{frame}}$.
  - Safety-critical industrial aerodynamic certification without full 3D `full-coupled-RANS` validation and experimental uncertainty bounds.

### 7. BibTeX Citation (`[literature]`)
```bibtex
@article{mcconkey2021curated,
  title   = {A curated dataset for data-driven turbulence modelling},
  author  = {McConkey, Ryley and Yee, Eugene and Lien, Fue-Sang},
  journal = {Scientific Data},
  volume  = {8},
  number  = {1},
  pages   = {255},
  year    = {2021},
  doi     = {10.1038/s41597-021-01034-2}
}
```

---

## Part B — Synthetic Square-Duct Verification Dataset (`generate_synthetic_square_duct_case`)

- **Implementation:** `generate_synthetic_square_duct_case(reynolds, grid_size=48, seed=0)` in `src/data/turbulence_dataset.py:216-338` `[code]`.
- **Config:** `configs/dataset/duct_synthetic.yaml` (`train_reynolds: [1800, 2500, 3500]`, `val_reynolds: [2900]`, `test_reynolds: [2000]`, `synthetic_grid_size: 48` `[code]`).
- **Constitutive Law & Geometry (`[code]` `src/data/turbulence_dataset.py:231-321`):**
  - Uniform wall-aligned grid on $[-1, 1]^2$ with analytic 8-fold symmetric axial velocity $U_x(y,z)$ and weak 8-vortex secondary streamfunction $\psi_{\text{sec}} \propto 0.015 (1-y^2)^2(1-z^2)^2(y^2-z^2)yz$.
  - Ground-truth anisotropy $b_{\text{ref}}$ constructed directly from 5 active Pope basis tensors ($T^{(1)}, T^{(2)}, T^{(3)}, T^{(4)}, T^{(6)}$) with closed-form rational coefficients depending on $(\lambda_1, \lambda_2, -\operatorname{tr}(A_k^2), \ln(Re/2000))$, then perturbed by symmetric traceless Gaussian noise ($\sigma = 1.5\times 10^{-3}$) and projected via `project_realizable`.
  - Random number generator seeded deterministically as `np.random.default_rng(seed + int(round(reynolds)))` (`line 229` `[code]`).
- **Strict Scope Warning:** Because `b_ref` lies inside the Pope basis by construction and the synthetic `grad_u` is **not** a solution of the RANS momentum equations, this dataset is strictly a **zero-download software, constitutive-recovery, and solver-coupling verification harness**. It MUST NEVER be cited as evidence of physical turbulence-modeling accuracy or out-of-distribution generalization.
