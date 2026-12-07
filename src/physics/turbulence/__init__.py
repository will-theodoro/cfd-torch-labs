"""3D RANS turbulence kinematics, Pope (1975) tensor basis, and realizability."""

from src.physics.turbulence.kinematics import (
    decompose_velocity_gradient,
    from_openfoam_grad,
    nondimensionalize_strain_rotation,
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
)

__all__ = [
    "anisotropy_eigenvalues",
    "anisotropy_from_reynolds_stress",
    "barycentric_coordinates",
    "barycentric_triangle_xy",
    "compute_pope_invariants",
    "compute_pope_tensor_basis",
    "decompose_velocity_gradient",
    "from_openfoam_grad",
    "is_realizable",
    "nondimensionalize_strain_rotation",
    "normalize_invariants",
    "project_realizable",
    "realizability_penalty_loss",
    "realizability_violation_rate",
    "reynolds_stress_from_anisotropy",
]
