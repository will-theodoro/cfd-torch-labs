"""Differentiable and PyTorch-native CFD solvers for a posteriori closure validation."""

from src.solvers.duct_secondary_rans import (
    SecondaryFlowSolution,
    compute_vorticity_source_torch,
    evaluate_aposteriori_duct_flow,
    solve_duct_secondary_flow,
    solve_poisson_dirichlet_2d,
)
from src.solvers.implicit_diff_rans import (
    CANONICAL_IMPLICIT_RANS_COUPLING,
    DifferentiableDuctRANS,
    duct_rans_fixed_point_step,
    solve_differentiable_duct_rans,
    velocities_from_streamfunction,
)

__all__ = [
    "CANONICAL_IMPLICIT_RANS_COUPLING",
    "DifferentiableDuctRANS",
    "SecondaryFlowSolution",
    "compute_vorticity_source_torch",
    "duct_rans_fixed_point_step",
    "evaluate_aposteriori_duct_flow",
    "solve_differentiable_duct_rans",
    "solve_duct_secondary_flow",
    "solve_poisson_dirichlet_2d",
    "velocities_from_streamfunction",
]
