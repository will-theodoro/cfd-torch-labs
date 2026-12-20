"""3D RANS turbulence kinematics, Pope (1975) tensor basis, and realizability."""

from src.physics.turbulence.conformal_uq import (
    estimate_likelihood_ratio_weights,
    evaluate_weighted_conformal_5dof,
    extract_5dof_components,
    weighted_conformal_quantile,
)
from src.physics.turbulence.frozen_rans import (
    RkTargetMode,
    compute_boussinesq_production,
    compute_frozen_rans_rk_target,
    compute_tke_production,
)
from src.physics.turbulence.kinematics import (
    compute_boussinesq_anisotropy,
    compute_optimal_eddy_viscosity,
    compute_rans_eddy_viscosity_anisotropy,
    decompose_velocity_gradient,
    effective_eddy_viscosity_from_g1,
    from_openfoam_grad,
    nondimensionalize_strain_rotation,
    split_implicit_explicit_anisotropy,
)
from src.physics.turbulence.pope_basis import (
    compute_pope_invariants,
    compute_pope_tensor_basis,
    normalize_invariants,
)
from src.physics.turbulence.realizability import (
    anisotropy_eigenvalues,
    anisotropy_from_reynolds_stress,
    barycentric_coordinates,
    barycentric_triangle_xy,
    is_realizable,
    project_realizable,
    realizability_penalty_loss,
    realizability_violation_rate,
    reynolds_stress_from_anisotropy,
    soft_lumley_realizable_map,
)
from src.physics.turbulence.wu2018_invariants import (
    WU2018_INVARIANT_NAMES,
    compute_wu2018_invariants,
    nondimensionalize_pressure_tke_gradients,
    vector_to_antisymmetric,
)

__all__ = [
    "RkTargetMode",
    "WU2018_INVARIANT_NAMES",
    "anisotropy_eigenvalues",
    "anisotropy_from_reynolds_stress",
    "barycentric_coordinates",
    "barycentric_triangle_xy",
    "compute_boussinesq_anisotropy",
    "compute_boussinesq_production",
    "compute_frozen_rans_rk_target",
    "compute_optimal_eddy_viscosity",
    "compute_pope_invariants",
    "compute_pope_tensor_basis",
    "compute_rans_eddy_viscosity_anisotropy",
    "compute_tke_production",
    "compute_wu2018_invariants",
    "decompose_velocity_gradient",
    "effective_eddy_viscosity_from_g1",
    "estimate_likelihood_ratio_weights",
    "evaluate_weighted_conformal_5dof",
    "extract_5dof_components",
    "from_openfoam_grad",
    "is_realizable",
    "nondimensionalize_pressure_tke_gradients",
    "nondimensionalize_strain_rotation",
    "normalize_invariants",
    "project_realizable",
    "realizability_penalty_loss",
    "realizability_violation_rate",
    "reynolds_stress_from_anisotropy",
    "soft_lumley_realizable_map",
    "split_implicit_explicit_anisotropy",
    "vector_to_antisymmetric",
    "weighted_conformal_quantile",
]
