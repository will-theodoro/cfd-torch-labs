"""Pope (1975) / Ling et al. (2016) integrity basis and scalar invariants for 3D RANS.

Mathematical remark:
    The 10 basis tensors T^(1)...T^(10) form a complete polynomial integrity basis for
    symmetric trace-free 3x3 tensors constructed from (S, R). Because the space of
    symmetric trace-free 3x3 matrices is 5-dimensional, the 10 tensors have pointwise
    rank at most 5 at any single spatial point; scalar coefficients g^(n) are therefore
    not uniquely identifiable without regularization (e.g., ``lambda_coeff_l2``).

References:
    - S. B. Pope, "A more general effective-viscosity hypothesis",
      Journal of Fluid Mechanics, Vol. 72, Part 2, pp. 331-340, 1975.
    - J. Ling, A. Kurzawski, and J. Templeton, "Reynolds averaged turbulence modelling
      using deep neural networks with embedded invariance",
      Journal of Fluid Mechanics, Vol. 807, pp. 155-166, 2016.
"""

from __future__ import annotations

import torch


def _trace(mat: torch.Tensor) -> torch.Tensor:
    """Compute matrix trace over the trailing (3, 3) dimensions -> shape (...)."""
    return torch.diagonal(mat, dim1=-2, dim2=-1).sum(dim=-1)


def _deviatoric(mat: torch.Tensor, coeff: float = 1.0 / 3.0) -> torch.Tensor:
    """Subtract coeff * tr(mat) * I so the resulting 3x3 tensor is trace-free."""
    eye = torch.eye(3, device=mat.device, dtype=mat.dtype)
    tr = _trace(mat).unsqueeze(-1).unsqueeze(-1)
    return mat - coeff * tr * eye


def compute_pope_invariants(s_hat: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """Compute the 5 independent scalar invariants of (S_hat, R_hat) from Pope (1975).

    Invariants:
        lambda_1 = tr(S^2) >= 0
        lambda_2 = tr(R^2) <= 0
        lambda_3 = tr(S^3)
        lambda_4 = tr(R^2 S)
        lambda_5 = tr(R^2 S^2)

    Args:
        s_hat: Nondimensional symmetric strain-rate tensor, shape (..., 3, 3).
        r_hat: Nondimensional antisymmetric rotation-rate tensor, shape (..., 3, 3).

    Returns:
        Tensor of shape (..., 5).
    """
    s2 = s_hat @ s_hat
    r2 = r_hat @ r_hat
    s3 = s2 @ s_hat

    lam1 = _trace(s2)
    lam2 = _trace(r2)
    lam3 = _trace(s3)
    lam4 = _trace(r2 @ s_hat)
    lam5 = _trace(r2 @ s2)

    return torch.stack([lam1, lam2, lam3, lam4, lam5], dim=-1)


def compute_pope_tensor_basis(s_hat: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """Compute the 10 symmetric, trace-free integrity-basis tensors T^(1)...T^(10).

    Every basis tensor T^(n) satisfies exact SO(3) rotational equivariance:
        T^(n)(Q S Q^T, Q R Q^T) = Q T^(n)(S, R) Q^T.

    Args:
        s_hat: Nondimensional symmetric strain-rate tensor, shape (..., 3, 3).
        r_hat: Nondimensional antisymmetric rotation-rate tensor, shape (..., 3, 3).

    Returns:
        Tensor of shape (..., 10, 3, 3).
    """
    s2 = s_hat @ s_hat
    r2 = r_hat @ r_hat
    sr = s_hat @ r_hat
    rs = r_hat @ s_hat
    rs2 = r_hat @ s2
    s2r = s2 @ r_hat
    r2s = r2 @ s_hat
    sr2 = s_hat @ r2
    r2s2 = r2 @ s2
    s2r2 = s2 @ r2

    eye = torch.eye(3, device=s_hat.device, dtype=s_hat.dtype)

    t1 = _deviatoric(s_hat)
    t2 = sr - rs
    t3 = _deviatoric(s2)
    t4 = _deviatoric(r2)
    t5 = rs2 - s2r
    t6 = r2s + sr2 - (2.0 / 3.0) * _trace(sr2).unsqueeze(-1).unsqueeze(-1) * eye
    t7 = r_hat @ sr2 - r2s @ r_hat
    t8 = s_hat @ rs2 - s2r @ s_hat
    t9 = r2s2 + s2r2 - (2.0 / 3.0) * _trace(s2r2).unsqueeze(-1).unsqueeze(-1) * eye
    t10 = r_hat @ s2r2 - r2s2 @ r_hat

    return torch.stack([t1, t2, t3, t4, t5, t6, t7, t8, t9, t10], dim=-3)


def normalize_invariants(invariants: torch.Tensor, mode: str = "rational") -> torch.Tensor:
    """Apply bounded nonlinear scaling to scalar invariants before feeding an MLP.

    Modes:
      - ``"rational"``:   x / (1 + |x|) -> maps (-inf, inf) into (-1, 1).
      - ``"signed_log"``: sign(x) * log1p(|x|) -> compresses heavy tails smoothly.
      - ``"none"``:       identity.
    """
    if mode == "rational":
        return invariants / (1.0 + invariants.abs())
    if mode == "signed_log":
        return torch.sign(invariants) * torch.log1p(invariants.abs())
    if mode == "none":
        return invariants
    raise ValueError(
        f"Unknown invariant normalization mode {mode!r}. "
        "Choose from ('rational', 'signed_log', 'none')."
    )
