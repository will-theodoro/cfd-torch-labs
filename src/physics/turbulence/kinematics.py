"""3D mean-flow kinematics and nondimensionalization for RANS turbulence modeling.

Convention (Pope 2000; Ling, Kurzawski & Templeton 2016):
    grad_u[..., i, j] = dU_i / dx_j
    S_ij = 0.5 * (dU_i/dx_j + dU_j/dx_i)  (symmetric strain-rate tensor)
    R_ij = 0.5 * (dU_i/dx_j - dU_j/dx_i)  (antisymmetric rotation-rate tensor)

Note: OpenFOAM's ``fvc::grad(U)`` returns dU_j / dx_i (the transpose). Use
``from_openfoam_grad`` before passing OpenFOAM tensors into this module.
"""

from __future__ import annotations

import torch


def from_openfoam_grad(grad_u_openfoam: torch.Tensor) -> torch.Tensor:
    """Convert OpenFOAM fvc::grad convention (dU_j/dx_i) to Pope/Ling convention (dU_i/dx_j)."""
    return grad_u_openfoam.transpose(-1, -2)


def decompose_velocity_gradient(
    grad_u: torch.Tensor,
    enforce_traceless_s: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose 3x3 velocity gradient grad_u[..., i, j] = dU_i/dx_j into (S, R).

    Args:
        grad_u: Tensor of shape (..., 3, 3).
        enforce_traceless_s: If True, removes residual numerical trace from S
            (enforcing exact incompressibility tr(S) = 0).

    Returns:
        Tuple (S, R) each of shape (..., 3, 3).
    """
    if grad_u.shape[-2:] != (3, 3):
        raise ValueError(f"Expected grad_u with trailing shape (3, 3), got {tuple(grad_u.shape)}")

    grad_u_t = grad_u.transpose(-1, -2)
    s_tensor = 0.5 * (grad_u + grad_u_t)
    r_tensor = 0.5 * (grad_u - grad_u_t)

    if enforce_traceless_s:
        eye = torch.eye(3, device=grad_u.device, dtype=grad_u.dtype)
        tr_s = torch.diagonal(s_tensor, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
        s_tensor = s_tensor - (tr_s / 3.0) * eye

    return s_tensor, r_tensor


def nondimensionalize_strain_rotation(
    s_tensor: torch.Tensor,
    r_tensor: torch.Tensor,
    k: torch.Tensor,
    epsilon: torch.Tensor,
    scaling: str = "ling2016",
    eps_floor: float = 1.0e-12,
    max_norm: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nondimensionalize S and R using turbulent time scale tau_t = k / epsilon.

    Supported scaling modes:
      - ``"ling2016"``: S_hat = (k / eps) * S, R_hat = (k / eps) * R.
      - ``"wu2018"``:   S_hat = S / (||S||_F + eps / k), R_hat = R / (||R||_F + eps / k),
                        which bounds norms in [0, 1] and improves numerical stability near walls.

    Args:
        s_tensor: Strain-rate tensor of shape (..., 3, 3).
        r_tensor: Rotation-rate tensor of shape (..., 3, 3).
        k: Turbulent kinetic energy of shape (...) or (..., 1).
        epsilon: Turbulent dissipation rate of shape (...) or (..., 1).
        scaling: ``"ling2016"`` or ``"wu2018"``.
        eps_floor: Minimum denominator safeguard against division by zero.
        max_norm: Optional Frobenius norm cap applied to S_hat and R_hat in ``"ling2016"`` mode.
    """
    k_val = k.reshape(s_tensor.shape[:-2] + (1, 1)).clamp_min(eps_floor)
    eps_val = epsilon.reshape(s_tensor.shape[:-2] + (1, 1)).clamp_min(eps_floor)

    if scaling == "ling2016":
        tau_t = k_val / eps_val
        s_hat = tau_t * s_tensor
        r_hat = tau_t * r_tensor
        if max_norm is not None:
            s_norm = torch.linalg.matrix_norm(s_hat, ord="fro", keepdim=True).clamp_min(eps_floor)
            r_norm = torch.linalg.matrix_norm(r_hat, ord="fro", keepdim=True).clamp_min(eps_floor)
            s_hat = s_hat * torch.clamp(max_norm / s_norm, max=1.0)
            r_hat = r_hat * torch.clamp(max_norm / r_norm, max=1.0)
        return s_hat, r_hat

    if scaling == "wu2018":
        inv_tau = eps_val / k_val
        s_norm = torch.linalg.matrix_norm(s_tensor, ord="fro", keepdim=True)
        r_norm = torch.linalg.matrix_norm(r_tensor, ord="fro", keepdim=True)
        s_hat = s_tensor / (s_norm + inv_tau)
        r_hat = r_tensor / (r_norm + inv_tau)
        return s_hat, r_hat

    raise ValueError(f"Unknown scaling {scaling!r}. Expected 'ling2016' or 'wu2018'.")
