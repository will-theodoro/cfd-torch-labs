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


def compute_boussinesq_anisotropy(
    grad_u: torch.Tensor,
    k: torch.Tensor,
    epsilon: torch.Tensor,
    c_mu: float = 0.09,
    eps_floor: float = 1.0e-12,
) -> torch.Tensor:
    """Compute the exact linear k-epsilon Boussinesq anisotropy tensor b_ij = -C_mu * (k/eps) * S_ij.

    Always uses the true physical strain-rate tensor S (traceless symmetric part of grad_u) and
    turbulent time scale tau_t = k / epsilon, independent of feature-nondimensionalization mode
    (``ling2016`` vs ``wu2018``) and without artificial norm capping.
    """
    s_tensor, _ = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    k_val = k.reshape(s_tensor.shape[:-2] + (1, 1)).clamp_min(eps_floor)
    eps_val = epsilon.reshape(s_tensor.shape[:-2] + (1, 1)).clamp_min(eps_floor)
    return -float(c_mu) * (k_val / eps_val) * s_tensor


def compute_rans_eddy_viscosity_anisotropy(
    grad_u: torch.Tensor,
    k: torch.Tensor,
    nut_rans: torch.Tensor,
    eps_floor: float = 1.0e-12,
) -> torch.Tensor:
    """Compute the actual baseline RANS linear anisotropy b_ij = -(nu_t,RANS / k) * S_ij.

    Uses the true solver eddy viscosity field ``nut_rans`` (e.g., k-omega SST including
    Menter's shear-stress limiter) rather than the unclipped C_mu * k^2 / eps approximation.
    """
    s_tensor, _ = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    k_val = k.reshape(s_tensor.shape[:-2] + (1, 1)).clamp_min(eps_floor)
    nut_val = nut_rans.reshape(s_tensor.shape[:-2] + (1, 1)).clamp_min(0.0)
    return -(nut_val / k_val) * s_tensor


def effective_eddy_viscosity_from_g1(
    g1: torch.Tensor,
    grad_u: torch.Tensor,
    k: torch.Tensor,
    epsilon: torch.Tensor,
    scaling: str = "ling2016",
    max_norm: float | None = None,
    eps_floor: float = 1.0e-12,
) -> torch.Tensor:
    """Recover the exact effective eddy viscosity nu_t^eff from linear basis coefficient g^(1).

    Since b^lin_ij = g^(1) * S_hat_ij = -(nu_t^eff / k) * S_ij:
      - ``"ling2016"``: S_hat = alpha * (k / eps) * S  =>  nu_t^eff = max(-g^(1), 0) * alpha * k^2 / eps
      - ``"wu2018"``:   S_hat = S / (||S||_F + eps/k) =>  nu_t^eff = max(-g^(1), 0) * k / (||S||_F + eps/k)
    where alpha = min(1, max_norm / ||(k/eps) S||_F) when max_norm is set.
    """
    s_tensor, _ = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    k_val = k.reshape(g1.shape).clamp_min(eps_floor)
    eps_val = epsilon.reshape(g1.shape).clamp_min(eps_floor)
    pos_neg_g1 = torch.clamp(-g1, min=0.0)

    if scaling == "ling2016":
        tau_t = k_val / eps_val
        if max_norm is not None:
            s_hat_norm = (
                tau_t * torch.linalg.matrix_norm(s_tensor, ord="fro").reshape(g1.shape)
            ).clamp_min(eps_floor)
            cap = torch.clamp(float(max_norm) / s_hat_norm, max=1.0)
            return pos_neg_g1 * cap * k_val * tau_t
        return pos_neg_g1 * k_val * tau_t

    if scaling == "wu2018":
        s_norm = torch.linalg.matrix_norm(s_tensor, ord="fro").reshape(g1.shape)
        denom = (s_norm + eps_val / k_val).clamp_min(eps_floor)
        return pos_neg_g1 * k_val / denom

    raise ValueError(f"Unknown scaling {scaling!r}. Expected 'ling2016' or 'wu2018'.")


def split_implicit_explicit_anisotropy(
    b_total: torch.Tensor,
    g1: torch.Tensor,
    grad_u: torch.Tensor,
    k: torch.Tensor,
    epsilon: torch.Tensor,
    scaling: str = "ling2016",
    max_norm: float | None = None,
    eps_floor: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Conservatively split anisotropy ``b_total`` into implicit diffusion and explicit source.

    Implements Wu, Xiao & Paterson's (2018) implicit/explicit Reynolds-stress decomposition
    while preserving **exact stress conservation** even in antidiffusive cells where
    ``g^(1) > 0``:

        nu_t^eff = max(-g^(1), 0) * scale(S, k, eps)   >= 0
        b_imp    = -(nu_t^eff / k) * S                 (treated implicitly via div(nu_t^eff grad U))
        b_exp    = b_total - b_imp                     (treated explicitly as a source term)

    Properties guaranteed for all signs of ``g^(1)``, both ``ling2016`` and ``wu2018`` scalings,
    and after optional Lumley realizability projection on ``b_total``:
      - ``nu_t^eff >= 0`` everywhere (diffusive operator remains unconditionally positive);
      - ``b_imp + b_exp == b_total`` identically (no stress is silently dropped when ``g^(1) > 0``:
        the antidiffusive ``g^(1) * T^(1)`` contribution moves cleanly into ``b_exp``);
      - When ``g^(1) <= 0``, ``b_imp == g^(1) * T^(1)`` identically.

    Returns:
        Tuple ``(b_implicit, b_explicit, nu_t_eff)``.
    """
    nu_t_eff = effective_eddy_viscosity_from_g1(
        g1=g1,
        grad_u=grad_u,
        k=k,
        epsilon=epsilon,
        scaling=scaling,
        max_norm=max_norm,
        eps_floor=eps_floor,
    )
    s_tensor, _ = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    k_val = k.reshape(s_tensor.shape[:-2] + (1, 1)).clamp_min(eps_floor)
    nu_t_reshaped = nu_t_eff.reshape(s_tensor.shape[:-2] + (1, 1))
    b_implicit = -(nu_t_reshaped / k_val) * s_tensor
    b_explicit = b_total - b_implicit
    return b_implicit, b_explicit, nu_t_eff


def compute_optimal_eddy_viscosity(
    b_ref: torch.Tensor,
    grad_u: torch.Tensor,
    k: torch.Tensor,
    eps_floor: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Wu, Xiao, Sun & Wang (2019) optimal eddy viscosity nu_t* and orthogonal split.

    Projects the reference DNS/LES anisotropy tensor ``b_ref`` onto the local traceless
    strain-rate tensor ``S`` to find the non-negative eddy viscosity minimizing
    ``||b_ref + (nu_t / k) S||_F^2``:

        nu_t*     = max(0, -k * <b_ref, S>_F / (||S||_F^2 + eps_floor))
        b_opt_lin = -(nu_t* / k) * S
        b_perp    = b_ref - b_opt_lin

    Mathematical guarantees (verified in ``float64``):
      - ``nu_t* >= 0`` everywhere (strictly diffusive / well-conditioned implicit RANS term);
      - ``nu_t*`` is strictly ``SO(3)`` rotationally invariant;
      - ``<b_perp, S>_F == 0`` on all cells with ``nu_t* > 0`` (exact orthogonality);
      - ``b_opt_lin + b_perp == b_ref`` identically everywhere.

    Returns:
        Tuple ``(nu_t_star, b_opt_lin, b_perp)`` with shapes ``(...,)``, ``(..., 3, 3)``,
        and ``(..., 3, 3)``.
    """
    s_tensor, _ = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    k_val = k.reshape(s_tensor.shape[:-2]).clamp_min(eps_floor)

    b_dot_s = torch.sum(b_ref * s_tensor, dim=(-2, -1))
    s_norm_sq = torch.sum(s_tensor * s_tensor, dim=(-2, -1))
    active = s_norm_sq > eps_floor
    safe_denom = torch.where(active, s_norm_sq, torch.ones_like(s_norm_sq))
    nu_t_star = torch.where(
        active,
        torch.clamp(-k_val * b_dot_s / safe_denom, min=0.0),
        torch.zeros_like(s_norm_sq),
    )

    b_opt_lin = -(nu_t_star / k_val).reshape(s_tensor.shape[:-2] + (1, 1)) * s_tensor
    b_perp = b_ref - b_opt_lin
    return nu_t_star, b_opt_lin, b_perp
