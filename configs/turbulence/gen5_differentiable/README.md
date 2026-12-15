# Gen 5 — Differentiable RANS (*Solver-in-the-Loop*) & FIML

**Status:** Active (Gen-5 Implicit Fixed-Point Adjoint implemented in `src/solvers/implicit_diff_rans.py`)

Hosts reproducible configurations for **model-consistent training** through the 2D differentiable square-duct RANS solver (`DifferentiableDuctRANS`) using $O(1)$-VRAM implicit fixed-point differentiation (canonical coupling regime: `semi-coupled`, per `PHYSICS_RULES.md` §1 & §8):

- `implicit_rans_duct_synthetic.yaml` — `ImplicitRansTBNN` ($C^\infty$ hard spectral Lumley realizability) trained jointly on *a priori* anisotropy MSE and *a posteriori* secondary-velocity loss via `DifferentiableDuctRANS` (`uv run python run.py --method tbnn --config configs/turbulence/gen5_differentiable/implicit_rans_duct_synthetic.yaml`).
