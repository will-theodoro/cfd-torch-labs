# Experiment Configurations (`configs/`)

All experiments in `cfd-torch-labs` are driven by self-contained, versioned YAML manifests so every figure and table in the repository is reproducible from a single command.

## Organization
- **[`pinn/`](./pinn/)** — **Track 1 (Foundations):** 2D steady incompressible Navier-Stokes lid-driven cavity PINNs (`primitive` and `streamfunction` formulations, validated against Ghia, Ghia & Shin 1982).
- **[`turbulence/`](./turbulence/)** — **Track 2 (Core Research):** Chronological evolution of data-driven RANS turbulence closures from the linear Boussinesq baseline (`gen0`) and Ling, Kurzawski & Templeton (2016) (`gen1`) through modern post-2016 developments (`gen2`–`gen5`), plus unified cross-generation benchmark suites (`suites/`).

See [`configs/turbulence/README.md`](./turbulence/README.md) for the scientific rationale behind the generation-indexed layout and exact reproduction commands.
