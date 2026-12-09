# Utility & Workflow Scripts (`scripts/`)

Standalone CLI helpers grouped by operational domain so researchers can run dataset ingestion, cross-generation benchmarks, and OpenFOAM deployment cleanly without navigating core library code.

## Organization
- **[`scripts/data/`](./data/):** Dataset acquisition and preprocessing pipelines.
  - `download_kaggle_dataset.py` — Kaggle CLI 2.x selective download for McConkey et al. (2021).
  - `prepare_mcconkey_duct.py` — Official CSV pair (`komegasst.csv` + `REF.csv`) conversion for the 16 square-duct DNS cases.
  - `prepare_mcconkey_all.py` — Full multi-geometry ingestion converting all 38 real McConkey DNS/LES cases across 6 flow families (`square_duct`, `periodic_hills`, `parametric_bumps`, `converging_diverging_channel`, `curved_backward_facing_step`, `flat_plate`) into `data/processed/<geometry>/` with `mcconkey_manifest.json`.
- **[`scripts/openfoam/`](./openfoam/):** OpenFOAM & Rust/C++ deployment bridge.
  - `export_tbnn_openfoam.py` — Exports trained checkpoints into TorchScript (`tbnn_openfoam.pt`) and portable JSON ABI v1.1 (`tbnn_weights.json`) consumed by `cfd-kernels-rs` and `cfd-openfoam-tbnn`.
  - `predict_openfoam_case.py` — Runs *a priori* TBNN inference directly on an OpenFOAM ASCII time directory (`gradU`, `k`, `epsilon`/`omega`).
- **`scripts/run_benchmark_suite.py`:** Executes a multi-generation YAML suite (`configs/turbulence/suites/*.yaml`) and generates provenance-tracked `suite_summary.{json,csv,md}` tables.
- **`scripts/benchmark_gpu.py`:** Hardware throughput benchmark across CPU/CUDA.

> Legacy flat script paths (`scripts/download_kaggle_dataset.py`, `scripts/prepare_mcconkey_duct.py`, `scripts/export_tbnn_openfoam.py`, `scripts/predict_openfoam_case.py`) remain available as thin compatibility wrappers so existing tutorials and commands keep working seamlessly.
