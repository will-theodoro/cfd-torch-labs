# Chronological Turbulence Closure Configurations (`configs/turbulence/`)

## Why This Directory Is Structured by Generation (`gen0` → `gen5`)

Data-driven RANS turbulence modeling has undergone distinct paradigm shifts since **Ling, Kurzawski & Templeton (2016)**. Mixing every architecture into a flat folder obscures *why* each generation emerged and makes fair side-by-side benchmarking difficult for external researchers.

Organizing configurations chronologically by scientific generation guarantees three things:
1. **Scientific traceability:** Each folder corresponds to a specific literature milestone and the exact physical/numerical limitation it was designed to solve.
2. **Strict apples-to-apples comparisons:** Every generation is evaluated on identical physical splits (**Leave-Re-Out** or **Leave-Geometry-Out**, never random cell splits) using identical metrics (Frobenius RMSE, component $R^2$, Lumley realizability, 5-DoF UQ coverage, and *a posteriori* velocity error).
3. **One-command reproducibility:** Any single generation runs via `run.py --method tbnn --config <yaml>`, and multi-generation comparison tables run via `scripts/run_benchmark_suite.py --suite <suite.yaml>`.

---

## Generation Map (Ling 2016 → 2026)

| Folder | Generation / Milestone | Core Problem Addressed | Key References | Status |
| :--- | :--- | :--- | :--- | :--- |
| [`gen0_baselines/`](./gen0_baselines/) | Linear Eddy Viscosity (Boussinesq / $k$-$\omega$ SST) | Physical reference; cannot predict Prandtl's 2nd-kind corner vortices ($b_{22}-b_{33}=0$) or separated wakes accurately | Boussinesq (1877); Menter (1994) | Implemented |
| [`gen1_ling2016/`](./gen1_ling2016/) | Classic TBNN (`LingTBNN`, Pope-5 + 10 basis tensors) | Embeds exact Galilean & $SO(3)$ rotational equivariance into neural RANS closures | Pope (1975); Ling, Kurzawski & Templeton (2016) | Implemented |
| [`gen2_wu2018_2019_uq/`](./gen2_wu2018_2019_uq/) | Bounded Wu-47 Invariants, Boussinesq Anchor, Optimal $\nu_t^*$ & UQ Ensembles | Eliminates near-wall basis blow-up, stabilizes implicit/explicit RANS coupling (`Wu2019OptimalNutTBNN`), adds Lumley realizability & calibrated 5-DoF epistemic/aleatoric UQ | Wu, Xiao & Paterson (2018); Wu et al. (2019); Geneva & Zabaras (2019); Seitzer et al. (2022) | Implemented (Leave-Re-Out + 5-geometry Leave-Geometry-Out) |
| [`gen3_sparta2020/`](./gen3_sparta2020/) | Sparse Symbolic Closures (**SpaRTA**) + $k/\omega$ Transport Residual ($R_k$) | Replaces opaque MLPs with interpretable sparse algebraic EARSMs and removes the frozen-$k/\omega$ ceiling in separated flows | Schmelzer, Dwight & Cinnella (2020); McConkey et al. (2022) | Planned (Phase 2) |
| [`gen4_nonlocal_graph/`](./gen4_nonlocal_graph/) | Non-Local Graph-TBNN (**G-TBNN**) + Hard Lumley Realizability | Breaks pointwise locality via $SO(3)$-equivariant mesh message passing and guarantees 0% Lumley violations by construction | Non-local GNN closures (2021–2025); Lumley (1978); Banerjee et al. (2007) | Planned (Phase 3) |
| [`gen5_differentiable/`](./gen5_differentiable/) | Differentiable RANS (*Solver-in-the-Loop*) & **FIML** | Closes the *a priori* vs *a posteriori* gap via implicit fixed-point differentiation on observable velocity errors & sparse-data field inversion | Parish & Duraisamy (2016); Holland et al. (2019); Duraisamy (2021); Brenner et al. (2022) | Planned (Phase 4) |
| [`suites/`](./suites/) | Multi-Generation Reproducible Benchmark Suites | Executes multiple generations on identical splits and outputs unified JSON/CSV/Markdown comparison tables with full git & config provenance | — | Implemented |

---

## Quick Reproduction Commands

> For full from-scratch setup (installing `uv`, GPU/CPU/MPS configuration, Kaggle McConkey DNS download/conversion, OpenFOAM export, and troubleshooting), see **[`docs/REPRODUCIBILITY.md`](../../docs/REPRODUCIBILITY.md)**.

### Single Generation (with Optional Hydra Overrides)
```bash
# Gen 1 — Classic Ling et al. (2016) on synthetic square duct
uv run python run.py --method tbnn --config configs/turbulence/gen1_ling2016/ling2016_duct_synthetic.yaml

# Gen 2 — Wu (2018) 47-invariant Deep Ensemble UQ on real McConkey DNS + Hydra CLI overrides
uv run python run.py --method tbnn \
  --config configs/turbulence/gen2_wu2018_2019_uq/wu2018_47inv_ensemble_uq_mcconkey_duct.yaml \
  training.lr=1e-3 seed=7

# Compose any Hydra combination on the fly (dataset x features x model x training)
uv run python run.py --method tbnn dataset=mcconkey_duct features=wu2018_wu47 model=residual_tbnn training=tbnn_mcconkey_dns
```

### Multi-Generation Suite (Unified Comparison Table)
```bash
# Synthetic constitutive-law recovery suite (fast, zero external data required)
uv run python scripts/run_benchmark_suite.py --suite configs/turbulence/suites/leave_re_out_duct_synthetic.yaml

# Real McConkey et al. (2021) square-duct DNS suite (Leave-Re-Out, unseen Re=2000)
uv run python scripts/run_benchmark_suite.py --suite configs/turbulence/suites/leave_re_out_mcconkey_duct.yaml
```
