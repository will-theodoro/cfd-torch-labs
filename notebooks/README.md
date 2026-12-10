# Interactive Jupyter Notebooks (`notebooks/`)

Self-contained, reproducible scientific laboratories built directly on top of **`src/`** and **Hydra `configs/`** (zero duplicated physics code, clean git-friendly `.ipynb` files without bloated binary outputs, and one-click **Google Colab** bootstrap support).

## Notebook Index

| # | Notebook | Track / Phase | Data Needed | Highlights |
| :---: | :--- | :--- | :--- | :--- |
| **01** | [`01_pinn_cavity_kovasznay_ghia1982.ipynb`](./01_pinn_cavity_kovasznay_ghia1982.ipynb) | Track 1 (PINNs) | Zero-download | Analytical Kovasznay (1948) `float64` MMS (`< 1e-11`), 2D Lid-Driven Cavity ($Re=100$) Adam → L-BFGS training, and Ghia et al. (1982) centerline validation |
| **02** | [`02_pope_basis_so3_and_lumley_realizability.ipynb`](./02_pope_basis_so3_and_lumley_realizability.ipynb) | Track 2 Foundations | Zero-download (`< 5 s`) | Exact $SO(3)$ invariance/equivariance (`< 1e-11`), Wu-47 functional Jacobian rank 11 & $O(3)$ parity (27/20), Wu (2019) optimal $\nu_t^*$ orthogonality (`< 1e-12`), and interactive Lumley/Banerjee barycentric triangle |
| **03** | [`03_ling2016_tbnn_classic_square_duct.ipynb`](./03_ling2016_tbnn_classic_square_duct.ipynb) | Gen 0 → Gen 1 (Ling 2016) | Auto-detects McConkey DNS (fallback: synthetic) | Faithful Ling, Kurzawski & Templeton (2016) 8×30 `LeakyReLU` Pope-5 `LingTBNN` vs linear Boussinesq on square duct, live `float64` $SO(3)$ rotation check on trained weights, learned $g^{(1\dots 10)}$ profile, Lumley realizability gap, and *a posteriori* 8 corner vortices |
| **04** | [`04_square_duct_dns_aposteriori_and_uq.ipynb`](./04_square_duct_dns_aposteriori_and_uq.ipynb) | Gen 2 (Wu 2018 + UQ) | Auto-detects McConkey DNS (fallback: synthetic) | `DeepEnsembleTBNN` (Wu-47 + bootstrapped UQ), 5-DoF Reliability Diagram (`ECE`), real $k$-$\omega$ SST `nut_rans` baseline, and stretched-mesh $96\times 96$ *a posteriori* validation against real DNS `u_ref` & `k_ref` |
| **05** | [`05_multigeometry_lgo_and_wu2019_optimal_nut.ipynb`](./05_multigeometry_lgo_and_wu2019_optimal_nut.ipynb) | Phase 1 (Leave-Geometry-Out) | Auto-detects 6-geometry McConkey (fallback: synthetic) | Hydra-composed controlled ablation (`LingTBNN` Pope-5 vs Wu-47 vs `ResidualTBNN` vs `Wu2019OptimalNutTBNN`) on 100% unseen separated `periodic_hills` + Wu (2019) conditioning diagnostics |
| **06** | [`06_openfoam_and_rust_deployment_bridge.ipynb`](./06_openfoam_and_rust_deployment_bridge.ipynb) | Deployment Bridge | Zero-download | Export to TorchScript (`tbnn_openfoam.pt`) & JSON ABI v1.1 (`tbnn_weights.json`), `fvc::grad(U)` transpose parity check, optional `cfd_kernels_rs` check, and end-to-end OpenFOAM ASCII `b_tbnn`/`R_tbnn`/`nut_tbnn` inference |
| **07** | [`07_aposteriori_rans_solver_and_stability.ipynb`](./07_aposteriori_rans_solver_and_stability.ipynb) | Solver V&V & Stability | Zero-download (`< 8 s`) | Stretched-mesh `float64` MMS (`solve_poisson_stretched_2d` & exact variable-$\nu_{\text{eff}}$ curl order 2.0), exact $b_{\text{imp}} + b_{\text{exp}} = b_{\text{total}}$ conservation under antidiffusive cells ($g^{(1)}>0$), and *a priori* → *a posteriori* error amplification |
| **08** | [`08_custom_closure_and_hydra_benchmark_guide.ipynb`](./08_custom_closure_and_hydra_benchmark_guide.ipynb) | Researcher Guide | Zero-download (`< 12 s`) | Plug a custom 25-line closure (`QuadraticEARSMDemo`) into `MODEL_REGISTRY`, pass the mandatory `float64` symmetry/trace/$SO(3)$/Lumley gate, and run a multi-seed (`mean ± std`) Hydra `run_benchmark_suite` comparison |
| **09** | [`09_pinn_streamfunction_and_cavity_re400.ipynb`](./09_pinn_streamfunction_and_cavity_re400.ipynb) | Track 1 Advanced (PINNs) | Zero-download | Side-by-side `primitive` vs exact divergence-free `streamfunction` ($\nabla \cdot \mathbf{u} \equiv 0$ by construction) at $Re=100$, plus $Re=400$ cavity with Random Fourier Features vs Ghia et al. (1982) |

## Running Locally

```bash
# Install JupyterLab into the uv environment (once)
uv pip install jupyterlab

# Launch JupyterLab from the repository root
uv run jupyter lab notebooks/
```

You can also open any `.ipynb` file directly in **VS Code** (selecting the `.venv` Python interpreter) or click the **"Open In Colab"** badge at the top of each notebook to run on a free cloud GPU.

## Execution Modes (`MODE = "quick"` vs `"full"`)

Every training notebook includes a top-level `MODE` switch:
- **`MODE = "quick"` (default):** Lightweight CPU-friendly configuration that finishes in seconds so you can verify every equation, training loop, and diagnostic plot immediately.
- **`MODE = "full"`:** Uses the full Hydra YAML hyperparameters (GPU recommended) to reproduce the published benchmarks in [`README.md`](../README.md) and [`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md).

## Git Hygiene & Verification

- Keep `.ipynb` outputs cleared before committing (`outputs: []`) so diffs stay clean and reviewable.
- Automated structural, syntax, and runtime smoke tests run in CI via [`tests/integration/test_notebooks.py`](../tests/integration/test_notebooks.py).
- Upcoming TBNN evolution phases will extend this series chronologically (`10_sparta_symbolic_and_tke_rk.ipynb`, `11_nonlocal_graph_tbnn_and_hard_realizability.ipynb`, `12_differentiable_rans_and_fiml.ipynb`).
