"""Realizability constraints, Lumley/Banerjee barycentric map, and Reynolds stress conversions.

References:
    - J. L. Lumley, "Computational modeling of turbulent flows", Adv. Appl. Mech. 18, 1978.
    - S. Banerjee, R. Krahl, F. Durst, and C. Zenger, "Presentation of anisotropy properties
      of turbulence, invariants versus eigenvalue approaches", J. Turbulence 8, N32, 2007.
"""

from __future__ import annotations

import math

import torch

_SQRT3_OVER_2 = math.sqrt(3.0) / 2.0


def anisotropy_from_reynolds_stress(
    reynolds_stress: torch.Tensor,
    k: torch.Tensor | None = None,
    eps_floor: float = 1.0e-12,
) -> torch.Tensor:
    """Convert Reynolds stress tensor R_ij = <u'_i u'_j> to anisotropy b_ij = R_ij/(2k) - delta_ij/3."""
    k_val = (
        0.5 * torch.diagonal(reynolds_stress, dim1=-2, dim2=-1).sum(dim=-1) if k is None else k
    )
    k_safe = k_val.reshape(reynolds_stress.shape[:-2] + (1, 1)).clamp_min(eps_floor)
    eye = torch.eye(3, device=reynolds_stress.device, dtype=reynolds_stress.dtype)
    return reynolds_stress / (2.0 * k_safe) - (1.0 / 3.0) * eye


def reynolds_stress_from_anisotropy(
    b_tensor: torch.Tensor,
    k: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct Reynolds stress tensor <u'_i u'_j> = 2k (b_ij + delta_ij / 3)."""
    k_val = k.reshape(b_tensor.shape[:-2] + (1, 1))
    eye = torch.eye(3, device=b_tensor.device, dtype=b_tensor.dtype)
    return 2.0 * k_val * (b_tensor + (1.0 / 3.0) * eye)


def anisotropy_eigenvalues(b_tensor: torch.Tensor) -> torch.Tensor:
    """Return sorted eigenvalues (lambda_1 >= lambda_2 >= lambda_3) of symmetric b_ij.

    Symmetrizes the input explicitly before calling ``torch.linalg.eigvalsh`` to guard
    against floating-point asymmetry.
    """
    b_sym = 0.5 * (b_tensor + b_tensor.transpose(-1, -2))
    eigs_asc = torch.linalg.eigvalsh(b_sym)
    return torch.flip(eigs_asc, dims=(-1,))


def is_realizable(b_tensor: torch.Tensor, tol: float = 1.0e-6) -> torch.Tensor:
    """Boolean mask checking physical realizability: -1/3 - tol <= lambda_alpha <= 2/3 + tol."""
    eigs = anisotropy_eigenvalues(b_tensor)
    low_ok = eigs[..., -1] >= (-1.0 / 3.0 - tol)
    high_ok = eigs[..., 0] <= (2.0 / 3.0 + tol)
    return low_ok & high_ok


def realizability_violation_rate(b_tensor: torch.Tensor, tol: float = 1.0e-6) -> float:
    """Fraction of samples violating Reynolds stress realizability in [0, 1]."""
    valid = is_realizable(b_tensor, tol=tol)
    return float(1.0 - valid.to(torch.float64).mean().item())


def realizability_penalty_loss(b_tensor: torch.Tensor) -> torch.Tensor:
    """Differentiable hinge-quadratic penalty enforcing -1/3 <= lambda_alpha(b) <= 2/3."""
    eigs = anisotropy_eigenvalues(b_tensor)
    low_viol = torch.relu((-1.0 / 3.0) - eigs)
    high_viol = torch.relu(eigs - (2.0 / 3.0))
    return torch.mean(low_viol**2 + high_viol**2)


def project_realizable(b_tensor: torch.Tensor, eps: float = 1.0e-9) -> torch.Tensor:
    """Isotropically contract unrealizable anisotropy tensors back into the Lumley triangle.

    Scales b -> alpha * b (preserving eigenvectors, symmetry, and zero trace) whenever
    lambda_min < -1/3 or lambda_max > 2/3.
    """
    b_sym = 0.5 * (b_tensor + b_tensor.transpose(-1, -2))
    # Remove any numerical trace drift
    eye = torch.eye(3, device=b_tensor.device, dtype=b_tensor.dtype)
    tr_b = torch.diagonal(b_sym, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    b_dev = b_sym - (tr_b / 3.0) * eye

    eigs = anisotropy_eigenvalues(b_dev)
    lam_max = eigs[..., 0]
    lam_min = eigs[..., -1]

    alpha_low = torch.where(
        lam_min < (-1.0 / 3.0),
        (1.0 / 3.0) / (-lam_min).clamp_min(eps),
        torch.ones_like(lam_min),
    )
    alpha_high = torch.where(
        lam_max > (2.0 / 3.0),
        (2.0 / 3.0) / lam_max.clamp_min(eps),
        torch.ones_like(lam_max),
    )
    alpha = torch.minimum(alpha_low, alpha_high).clamp(min=0.0, max=1.0)
    return b_dev * alpha.unsqueeze(-1).unsqueeze(-1)


def barycentric_coordinates(b_tensor: torch.Tensor) -> torch.Tensor:
    """Compute Banerjee et al. (2007) barycentric coordinates (C_1c, C_2c, C_3c).

    Vertices:
      - 1-component (1C): (1, 0, 0)  <->  lambda = (2/3, -1/3, -1/3)
      - 2-component (2C): (0, 1, 0)  <->  lambda = (1/6,  1/6, -1/3)
      - 3-component (3C): (0, 0, 1)  <->  lambda = (0, 0, 0) (isotropic)
    """
    eigs = anisotropy_eigenvalues(b_tensor)
    lam1, lam2, lam3 = eigs[..., 0], eigs[..., 1], eigs[..., 2]
    c1c = lam1 - lam2
    c2c = 2.0 * (lam2 - lam3)
    c3c = 3.0 * lam3 + 1.0
    return torch.stack([c1c, c2c, c3c], dim=-1)


def barycentric_triangle_xy(b_tensor: torch.Tensor) -> torch.Tensor:
    """Map anisotropy tensor b_ij to 2D equilateral barycentric triangle coordinates (x_B, y_B).

    Triangle vertices:
      - x_2c = (0.0, 0.0)
      - x_1c = (1.0, 0.0)
      - x_3c = (0.5, sqrt(3)/2)
    """
    coords = barycentric_coordinates(b_tensor)
    c1c, c3c = coords[..., 0], coords[..., 2]
    x_b = c1c + 0.5 * c3c
    y_b = _SQRT3_OVER_2 * c3c
    return torch.stack([x_b, y_b], dim=-1)
