"""Wu, Xiao & Paterson (2018) 47 minimal integrity basis scalar invariants.

Constructs the complete set of 47 SO(3)-invariant scalar features from one symmetric
trace-free tensor S and three antisymmetric tensors {R, A_p, A_k}, where A_p and A_k
encode the nondimensionalized pressure gradient and TKE gradient as skew-symmetric
tensors via the Levi-Civita dual: (A_v)_ij = -epsilon_ijk v_k.

Mathematical remarks:
  - Polynomial integrity basis vs. functional basis: the input tuple {S, R, A_p, A_k}
    carries 5 + 3 + 3 + 3 = 14 components minus 3 SO(3) rotational degrees of freedom =
    11 independent functional degrees of freedom (the numerical Jacobian rank is 11).
    The 47 invariants form a minimal *polynomial integrity basis*, not a minimal
    functional basis; downstream networks should expect collinearity across features.
  - Proper rotation SO(3) vs. full orthogonal group O(3): because A_p and A_k are built
    via the Levi-Civita pseudotensor from polar vectors (grad p, grad k), 20 of the 47
    invariants are odd (flip sign) under improper reflections Q in O(3) \\ SO(3), while
    27 are even. All 47 are strictly invariant under proper rotations Q in SO(3).

Reference:
    J.-L. Wu, H. Xiao, and E. G. Paterson, "Physics-informed machine learning approach
    for augmenting turbulence models: A comprehensive framework",
    Physical Review Fluids, Vol. 3, 074602, 2018.
"""

from __future__ import annotations

import torch

WU2018_INVARIANT_NAMES: tuple[str, ...] = (
    # Pure S (2)
    "tr(S^2)",
    "tr(S^3)",
    # Pure antisymmetric {R, A_p, A_k} (7)
    "tr(R^2)",
    "tr(A_p^2)",
    "tr(A_k^2)",
    "tr(R A_p)",
    "tr(R A_k)",
    "tr(A_p A_k)",
    "tr(R A_p A_k)",
    # S with one antisymmetric tensor (9)
    "tr(R^2 S)",
    "tr(A_p^2 S)",
    "tr(A_k^2 S)",
    "tr(R^2 S^2)",
    "tr(A_p^2 S^2)",
    "tr(A_k^2 S^2)",
    "tr(R^2 S R S^2)",
    "tr(A_p^2 S A_p S^2)",
    "tr(A_k^2 S A_k S^2)",
    # S with two antisymmetric tensors (24)
    "tr(R A_p S)",
    "tr(R A_k S)",
    "tr(A_p A_k S)",
    "tr(R A_p S^2)",
    "tr(R A_k S^2)",
    "tr(A_p A_k S^2)",
    "tr(R^2 A_p S)",
    "tr(A_p^2 R S)",
    "tr(R^2 A_k S)",
    "tr(A_k^2 R S)",
    "tr(A_p^2 A_k S)",
    "tr(A_k^2 A_p S)",
    "tr(R^2 A_p S^2)",
    "tr(A_p^2 R S^2)",
    "tr(R^2 A_k S^2)",
    "tr(A_k^2 R S^2)",
    "tr(A_p^2 A_k S^2)",
    "tr(A_k^2 A_p S^2)",
    "tr(R^2 S A_p S^2)",
    "tr(A_p^2 S R S^2)",
    "tr(R^2 S A_k S^2)",
    "tr(A_k^2 S R S^2)",
    "tr(A_p^2 S A_k S^2)",
    "tr(A_k^2 S A_p S^2)",
    # S with all three antisymmetric tensors (5)
    "tr(R A_p A_k S)",
    "tr(R A_k A_p S)",
    "tr(R A_p A_k S^2)",
    "tr(R A_k A_p S^2)",
    "tr(R A_p S A_k S^2)",
)


def _trace(mat: torch.Tensor) -> torch.Tensor:
    return torch.diagonal(mat, dim1=-2, dim2=-1).sum(dim=-1)


def vector_to_antisymmetric(vec: torch.Tensor) -> torch.Tensor:
    """Map 3D vector field v (..., 3) to skew-symmetric tensor A_ij = -epsilon_ijk v_k.

    Equivariant under proper rotations Q in SO(3): A(Q v) = Q A(v) Q^T.
    """
    if vec.shape[-1] != 3:
        raise ValueError(f"Expected trailing dimension 3 for vector field, got {tuple(vec.shape)}")

    v1 = vec[..., 0]
    v2 = vec[..., 1]
    v3 = vec[..., 2]
    z = torch.zeros_like(v1)

    row0 = torch.stack([z, -v3, v2], dim=-1)
    row1 = torch.stack([v3, z, -v1], dim=-1)
    row2 = torch.stack([-v2, v1, z], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def nondimensionalize_pressure_tke_gradients(
    grad_p: torch.Tensor,
    grad_k: torch.Tensor,
    k: torch.Tensor,
    epsilon: torch.Tensor,
    u_mean: torch.Tensor | None = None,
    grad_u: torch.Tensor | None = None,
    rho: float = 1.0,
    eps_floor: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build bounded, dimensionally consistent antisymmetric tensors (A_p, A_k).

    Follows Wu, Xiao & Paterson (2018) Table I:
      - grad_k_hat = grad_k / (||grad_k||_2 + epsilon / sqrt(k))
      - grad_p_hat = grad_p / (||grad_p||_2 + rho * ||(U . grad) U||_2)
        (falls back to rho * epsilon / sqrt(k) when U or grad_u is omitted; same dimensions).
    """
    k_safe = k.reshape(grad_k.shape[:-1] + (1,)).clamp_min(eps_floor)
    eps_safe = epsilon.reshape(grad_k.shape[:-1] + (1,)).clamp_min(eps_floor)
    turb_accel_scale = eps_safe / torch.sqrt(k_safe)  # [L T^-2]

    grad_k_norm = torch.linalg.vector_norm(grad_k, dim=-1, keepdim=True)
    grad_k_hat = grad_k / (grad_k_norm + turb_accel_scale).clamp_min(eps_floor)

    grad_p_norm = torch.linalg.vector_norm(grad_p, dim=-1, keepdim=True)
    if u_mean is not None and grad_u is not None:
        # Convective acceleration (U . grad) U_i = grad_u[..., i, j] U_j
        conv_accel = torch.einsum("...ij,...j->...i", grad_u, u_mean)
        p_scale = rho * torch.linalg.vector_norm(conv_accel, dim=-1, keepdim=True)
        # Fallback blend where convective acceleration vanishes (e.g., stagnant core)
        p_scale = torch.maximum(p_scale, 1e-6 * rho * turb_accel_scale)
    else:
        p_scale = rho * turb_accel_scale
    grad_p_hat = grad_p / (grad_p_norm + p_scale).clamp_min(eps_floor)

    return vector_to_antisymmetric(grad_p_hat), vector_to_antisymmetric(grad_k_hat)


def compute_wu2018_invariants(
    s_hat: torch.Tensor,
    r_hat: torch.Tensor,
    a_p: torch.Tensor,
    a_k: torch.Tensor,
) -> torch.Tensor:
    """Compute the 47 minimal-integrity-basis scalar invariants of {S, R, A_p, A_k}.

    Args:
        s_hat: Nondimensional symmetric traceless strain-rate tensor, shape (..., 3, 3).
        r_hat: Nondimensional antisymmetric rotation-rate tensor, shape (..., 3, 3).
        a_p: Nondimensional antisymmetric pressure-gradient tensor, shape (..., 3, 3).
        a_k: Nondimensional antisymmetric TKE-gradient tensor, shape (..., 3, 3).

    Returns:
        Tensor of shape (..., 47).
    """
    s = s_hat
    r = r_hat
    s2 = s @ s
    s3 = s2 @ s
    r2 = r @ r
    ap2 = a_p @ a_p
    ak2 = a_k @ a_k

    # Frequently reused products
    rap = r @ a_p
    rak = r @ a_k
    apak = a_p @ a_k
    r2s = r2 @ s
    ap2s = ap2 @ s
    ak2s = ak2 @ s

    invariants = [
        # Pure S (2)
        _trace(s2),
        _trace(s3),
        # Pure antisymmetric (7)
        _trace(r2),
        _trace(ap2),
        _trace(ak2),
        _trace(rap),
        _trace(rak),
        _trace(apak),
        _trace(rap @ a_k),
        # S + 1 antisymmetric (9)
        _trace(r2s),
        _trace(ap2s),
        _trace(ak2s),
        _trace(r2 @ s2),
        _trace(ap2 @ s2),
        _trace(ak2 @ s2),
        _trace(r2s @ r @ s2),
        _trace(ap2s @ a_p @ s2),
        _trace(ak2s @ a_k @ s2),
        # S + 2 antisymmetric (24)
        _trace(rap @ s),
        _trace(rak @ s),
        _trace(apak @ s),
        _trace(rap @ s2),
        _trace(rak @ s2),
        _trace(apak @ s2),
        _trace(r2 @ a_p @ s),
        _trace(ap2 @ r @ s),
        _trace(r2 @ a_k @ s),
        _trace(ak2 @ r @ s),
        _trace(ap2 @ a_k @ s),
        _trace(ak2 @ a_p @ s),
        _trace(r2 @ a_p @ s2),
        _trace(ap2 @ r @ s2),
        _trace(r2 @ a_k @ s2),
        _trace(ak2 @ r @ s2),
        _trace(ap2 @ a_k @ s2),
        _trace(ak2 @ a_p @ s2),
        _trace(r2s @ a_p @ s2),
        _trace(ap2s @ r @ s2),
        _trace(r2s @ a_k @ s2),
        _trace(ak2s @ r @ s2),
        _trace(ap2s @ a_k @ s2),
        _trace(ak2s @ a_p @ s2),
        # S + 3 antisymmetric (5)
        _trace(rap @ a_k @ s),
        _trace(rak @ a_p @ s),
        _trace(rap @ a_k @ s2),
        _trace(rak @ a_p @ s2),
        _trace(rap @ s @ a_k @ s2),
    ]
    return torch.stack(invariants, dim=-1)
