# Scientific Verification & Integration Tests (`tests/`)

Tests are grouped by verification layer so mathematical invariants (`float64`) remain clearly separated from architecture checks, PDE solvers, and end-to-end pipelines:

- **`tests/physics/`** — `float64` analytical & symmetry verification (Kovasznay 1948 MMS, Pope 5/10 $SO(3)$ equivariance `< 1e-11`, Wu-47 invariants, Wu 2019 optimal $\nu_t^*$ & Leave-Geometry-Out splits, Lumley/Banerjee realizability).
- **`tests/models/`** — PINN & TBNN model forward/shape/activation checks, samplers, and benchmark metrics.
- **`tests/solvers/`** — 2D spectral DST-I Poisson, uniform-solver implicit/explicit split invariance (`exact_variable_viscosity_curl_2d`), and full stretched-mesh secondary-flow RANS MMS + Roache GCI (`n = 33, 65, 129`) verification.
- **`tests/integration/`** — End-to-end training smoke tests, CUDA VRAM budget & zero-leak guard (`tests/conftest.py`, `test_tbnn_cuda_vram_budget`), Hydra config composition tests, Kaggle/McConkey ingestion, OpenFOAM ABI v1.1 export parity, audit regression tests (including MPS fallback, stretched-grid FV Poisson & exact variable-$\nu_{\text{eff}}$ curl MMS, direct DNS `u_ref`/`k_ref` validation, ensemble bootstrap, 5-DoF split-conformal UQ & reliability diagrams/ECE, SST `nut_rans`, paired multi-seed statistics/CI95), multi-generation `benchmark_suite` tests, and automated Jupyter notebook schema/hygiene + live execution + inline-backend tests (`test_notebooks.py`) (**99 collected tests** total: 98 CPU + 1 CUDA VRAM guard).

Run the entire suite via:
```bash
uv run pytest -v
```
