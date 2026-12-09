# Hydra Configuration Tree (`configs/`)

All experiments in `cfd-torch-labs` use **[Hydra](https://hydra.cc/) + OmegaConf** for modular, composable, zero-duplication experiment configuration, backed by strict Python `dataclass` validation (`src/pipelines/pinn_config.py`, `src/pipelines/tbnn_config.py`).

## Directory Layout
- **`config.yaml` / `pinn_config.yaml`** — Root Hydra entry configs for Track 2 (TBNN) and Track 1 (PINN).
- **Composable Config Groups (Track 2 TBNN):**
  - `dataset/` — Reusable flow datasets and physical splits (`duct_synthetic.yaml`, `mcconkey_duct.yaml`, `mcconkey_lgo_periodic_hills.yaml`, `mcconkey_lgo_cbfs.yaml`) — defined **once** and shared across all closure generations.
  - `features/` — Scaling and invariant bases (`pope5_ling2016.yaml`, `wu2018_pope5.yaml`, `wu2018_wu47.yaml`).
  - `model/` — Registered closure topologies (`boussinesq.yaml`, `ling_tbnn.yaml`, `residual_tbnn.yaml`, `wu2019_optimal_nut.yaml`, `ensemble_tbnn.yaml`) with automatic `n_invariants` inference.
  - `training/` — Optimization and solver schedules (`boussinesq_eval.yaml`, `tbnn_synthetic.yaml`, `tbnn_mcconkey_dns.yaml`, `tbnn_mcconkey_multigeom.yaml`).
- **[`pinn/`](./pinn/)** — **Track 1 (Foundations):** 2D steady incompressible Navier-Stokes cavity PINNs (`primitive` & `streamfunction`, validated against Ghia et al. 1982).
- **[`turbulence/`](./turbulence/)** — **Track 2 (Chronological Presets & Suites):** Generation-indexed Hydra presets (`gen0_baselines` → `gen5_differentiable`) composing the groups above, plus unified multi-generation `suites/`.

## Hydra Composition, CLI Overrides & Sweeps
```bash
# 1. Run a chronological preset with arbitrary Hydra dotlist overrides
uv run python run.py --method tbnn \
  --config configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_mcconkey_duct.yaml \
  training.lr=1e-3 model.hidden_dim=128 seed=7

# 2. Compose any dataset x features x model x training combination on the fly
uv run python run.py --method tbnn \
  dataset=mcconkey_duct features=wu2018_wu47 model=residual_tbnn training=tbnn_mcconkey_dns

# 3. Preview the resolved Hydra YAML without starting training
uv run python run.py --method tbnn --print-config dataset=duct_synthetic features=wu2018_wu47 model=residual_tbnn

# 4. Run a Cartesian multirun sweep across seeds / learning rates
uv run python run.py --method tbnn --multirun seed=42,123 training.lr=1e-3,2e-3
```

See [`configs/turbulence/README.md`](./turbulence/README.md) for the chronological generation map and [`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) for the step-by-step scenario cookbook.

## Reference
```bibtex
@Misc{Yadan2019Hydra,
  author =       {Omry Yadan},
  title =        {Hydra - A framework for elegantly configuring complex applications},
  howpublished = {Github},
  year =         {2019},
  url =          {https://github.com/hydra-ecosystem/hydra}
}
```
