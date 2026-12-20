"""k-Corrective Frozen-RANS TKE transport residual (R_k) operators (Schmelzer et al. 2020).

All operators are strictly SO(3)-invariant and dimensionally consistent:
    - TKE production:        P_k = -2 k (b_ij S_ij)         [m^2 / s^3]
    - Boussinesq production: P_k^B = 2 nu_t (S_ij S_ij)     [m^2 / s^3]
    - Dimensionless residual: r_k = R_k / (2 k omega)       [dimensionless]

In Menter (2003) k-omega SST, injecting R_k = 2 k omega r_k into the k-equation
yields effective dissipation rate (beta* - 2 r_k) k omega. Bounding
2 r_k <= (1 - min_diss_frac) * beta* (default 0.7 * beta*, i.e., r_k <= 0.0315)
mathematically guarantees strictly positive net dissipation and k-positivity
in full-coupled-RANS CFD solvers.
"""

from __future__ import annotations

from typing import Literal

import torch

from src.physics.turbulence.kinematics import decompose_velocity_gradient

RkTargetMode = Literal["k_deficit_ratio", "production_defect"]


def compute_tke_production(
    b_aniso: torch.Tensor,
    s_tensor: torch.Tensor,
    k: torch.Tensor,
) -> torch.Tensor:
    """Compute exact Reynolds-stress TKE production P_k = -2 k (b_ij S_ij)."""
    b_dot_s = torch.sum(b_aniso * s_tensor, dim=(-2, -1))
    return -2.0 * k * b_dot_s


def compute_boussinesq_production(
    nut_rans: torch.Tensor,
    s_tensor: torch.Tensor,
) -> torch.Tensor:
    """Compute baseline eddy-viscosity TKE production P_k^B = 2 nu_t (S_ij S_ij)."""
    s_dot_s = torch.sum(s_tensor * s_tensor, dim=(-2, -1))
    return 2.0 * nut_rans * s_dot_s


def compute_frozen_rans_rk_target(
    grad_u: torch.Tensor,
    k_rans: torch.Tensor,
    k_dns: torch.Tensor,
    omega_rans: torch.Tensor,
    b_dns: torch.Tensor | None = None,
    nut_rans: torch.Tensor | None = None,
    *,
    beta_star: float = 0.09,
    mode: RkTargetMode = "k_deficit_ratio",
    rk_clip_min: float = -0.045,
    rk_clip_max: float = 0.0315,
    eps_floor: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute k-corrective frozen-RANS residual R_k and dimensionless r_k = R_k / (2 k omega).

    Args:
        grad_u: Velocity gradient tensor of shape (..., 3, 3) in Pope convention dU_i/dx_j.
        k_rans: Baseline RANS TKE of shape (...).
        k_dns: Reference DNS/LES TKE of shape (...).
        omega_rans: Baseline RANS specific dissipation rate of shape (...).
        b_dns: Optional DNS anisotropy tensor (..., 3, 3) (required for ``"production_defect"``).
        nut_rans: Optional baseline RANS eddy viscosity (...) (required for ``"production_defect"``).
        beta_star: SST dissipation constant (default 0.09).
        mode:
            - ``"k_deficit_ratio"``: Equilibrium k-scale lift
              ``r_k = (beta_star / 2) * (1 - k_rans / k_dns)``, yielding
              ``k_eq / k_rans = beta_star / (beta_star - 2 r_k) = k_dns / k_rans``
              when paired with calibrated SST shear production (e.g. ``sstOrthogonal``).
            - ``"production_defect"``: Combined production & dissipation imbalance
              ``R_k = beta_star * (k_dns - k_rans) * omega_rans + (P_k^B - P_k^DNS(k_dns))``
              normalized by ``2 * k_dns * omega_rans``.
        rk_clip_min: Lower stability bound on dimensionless ``r_k``.
        rk_clip_max: Upper stability bound on dimensionless ``r_k`` (strictly ``< beta_star / 2``
            to guarantee strictly positive net dissipation ``beta_star - 2 r_k > 0``).
        eps_floor: Numerical positivity safeguard.

    Returns:
        Tuple ``(r_k_dimless, R_k)`` both of shape ``(...)``.
    """
    if rk_clip_max >= 0.5 * beta_star:
        raise ValueError(
            f"rk_clip_max={rk_clip_max} must be strictly less than beta_star/2={0.5 * beta_star} "
            "to guarantee positive net TKE dissipation."
        )

    k_r = k_rans.clamp_min(eps_floor)
    k_d = k_dns.clamp_min(eps_floor)
    om = omega_rans.clamp_min(eps_floor)

    if mode == "k_deficit_ratio":
        r_k = 0.5 * beta_star * (1.0 - k_r / k_d)
        r_k = torch.clamp(r_k, min=rk_clip_min, max=rk_clip_max)
        rk_phys = 2.0 * k_d * om * r_k
        return r_k, rk_phys

    if mode == "production_defect":
        if b_dns is None or nut_rans is None:
            raise ValueError(
                "mode='production_defect' requires both b_dns and nut_rans tensors."
            )
        s_tensor, _ = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
        pk_bouss = compute_boussinesq_production(nut_rans, s_tensor)
        pk_dns = compute_tke_production(b_dns, s_tensor, k_d)
        denom = (2.0 * k_d * om).clamp_min(eps_floor)
        rk_raw = beta_star * (k_d - k_r) * om + (pk_bouss - pk_dns)
        r_k = torch.clamp(rk_raw / denom, min=rk_clip_min, max=rk_clip_max)
        rk_phys = denom * r_k
        return r_k, rk_phys

    raise ValueError(
        f"Unknown mode {mode!r}. Expected 'k_deficit_ratio' or 'production_defect'."
    )
