"""Differentiable and PyTorch-native CFD solvers for a posteriori closure validation."""

from src.solvers.duct_secondary_rans import (
    SecondaryFlowSolution,
    compute_vorticity_source_torch,
    evaluate_aposteriori_duct_flow,
    solve_duct_secondary_flow,
    solve_poisson_dirichlet_2d,
)

__all__ = [
    "SecondaryFlowSolution",
    "compute_vorticity_source_torch",
    "evaluate_aposteriori_duct_flow",
    "solve_duct_secondary_flow",
    "solve_poisson_dirichlet_2d",
]
