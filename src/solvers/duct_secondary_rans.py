"""PyTorch a posteriori 2D square-duct secondary-flow RANS solver (vorticity-streamfunction).

Propagates predicted Reynolds stress anisotropy b_ij into the steady, fully-developed
cross-sectional RANS equations on (y, z) in [-h, h]^2 to verify whether a turbulence
closure reproduces Prandtl's 8 corner secondary vortices of the second kind:

    V dOmega/dy + W dOmega/dz = div(nu_eff * grad(Omega)) + S_Omega(b, k)
    nabla^2 Psi = -Omega,       Psi = 0 on walls
    V = dPsi/dz,  W = -dPsi/dy,  V = W = 0 on walls

where the anisotropic turbulent vorticity source is:
    S_Omega = d^2/(dy dz)[2k (b_22 - b_33)] + (d^2/dz^2 - d^2/dy^2)[2k b_23].
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class SecondaryFlowSolution:
    """Converged 2D square-duct secondary flow fields and solver diagnostics."""

    psi: np.ndarray  # (ny, nz) cross-sectional streamfunction
    omega: np.ndarray  # (ny, nz) longitudinal vorticity Omega_x
    v_mean: np.ndarray  # (ny, nz) transverse velocity V = dPsi/dz
    w_mean: np.ndarray  # (ny, nz) transverse velocity W = -dPsi/dy
    source: np.ndarray  # (ny, nz) turbulent vorticity source S_Omega
    iterations: int
    final_rel_change: float
    converged: bool


def _dst1_1d(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Unnormalized 1D Type-I Discrete Sine Transform via real FFT."""
    n = x.shape[dim]
    x_perm = x.movedim(dim, -1)
    zeros = torch.zeros_like(x_perm[..., :1])
    padded = torch.cat([zeros, x_perm, zeros, -torch.flip(x_perm, dims=(-1,))], dim=-1)
    fft_imag = torch.fft.rfft(padded, dim=-1).imag
    out = -0.5 * fft_imag[..., 1 : n + 1]
    return out.movedim(-1, dim)


def solve_poisson_dirichlet_2d(
    rhs_interior: torch.Tensor,
    dy: float,
    dz: float,
) -> torch.Tensor:
    """Solve 5-point discrete Poisson equation nabla_h^2 u = rhs_interior with u=0 on boundary.

    Uses exact 2D DST-I spectral diagonalization in O(N^2 log N) time on CPU or CUDA.

    Args:
        rhs_interior: Interior right-hand side tensor of shape (ny - 2, nz - 2).
        dy: Grid spacing along axis 0 (y).
        dz: Grid spacing along axis 1 (z).

    Returns:
        Full grid tensor u of shape (ny, nz) with exact zero Dirichlet boundary values.
    """
    my, mz = rhs_interior.shape
    device = rhs_interior.device
    dtype = rhs_interior.dtype

    py = torch.arange(1, my + 1, device=device, dtype=dtype)
    pz = torch.arange(1, mz + 1, device=device, dtype=dtype)

    eig_y = (-4.0 / (dy * dy)) * torch.sin(0.5 * math.pi * py / (my + 1)) ** 2
    eig_z = (-4.0 / (dz * dz)) * torch.sin(0.5 * math.pi * pz / (mz + 1)) ** 2
    denom = eig_y.unsqueeze(1) + eig_z.unsqueeze(0)

    rhs_hat = _dst1_1d(_dst1_1d(rhs_interior, dim=0), dim=1)
    u_hat = rhs_hat / denom
    scale = (2.0 / (my + 1)) * (2.0 / (mz + 1))
    u_int = scale * _dst1_1d(_dst1_1d(u_hat, dim=0), dim=1)

    u_full = torch.zeros((my + 2, mz + 2), device=device, dtype=dtype)
    u_full[1:-1, 1:-1] = u_int
    return u_full


def compute_vorticity_source_torch(
    b_grid: torch.Tensor,
    k_grid: torch.Tensor,
    dy: float,
    dz: float,
) -> torch.Tensor:
    """Compute S_Omega = d^2/(dy dz)[2k(b_22 - b_33)] + (d^2/dz^2 - d^2/dy^2)[2k b_23].

    Uses 2nd-order central differences on the interior (1:-1, 1:-1) and sets wall
    values to zero (fluctuations vanish at no-slip walls).
    """
    normal_diff = 2.0 * k_grid * (b_grid[:, :, 1, 1] - b_grid[:, :, 2, 2])
    shear_yz = 2.0 * k_grid * b_grid[:, :, 1, 2]

    source = torch.zeros_like(k_grid)
    # Mixed derivative d^2 f / (dy dz) at (i, j)
    d2_dydz = (
        normal_diff[2:, 2:]
        - normal_diff[2:, :-2]
        - normal_diff[:-2, 2:]
        + normal_diff[:-2, :-2]
    ) / (4.0 * dy * dz)

    d2_dy2 = (shear_yz[2:, 1:-1] - 2.0 * shear_yz[1:-1, 1:-1] + shear_yz[:-2, 1:-1]) / (dy * dy)
    d2_dz2 = (shear_yz[1:-1, 2:] - 2.0 * shear_yz[1:-1, 1:-1] + shear_yz[1:-1, :-2]) / (dz * dz)

    source[1:-1, 1:-1] = d2_dydz + (d2_dz2 - d2_dy2)
    return source


def solve_duct_secondary_flow(
    b_grid: np.ndarray | torch.Tensor,
    k_grid: np.ndarray | torch.Tensor,
    dy: float,
    dz: float,
    nu: float,
    nu_t_grid: np.ndarray | torch.Tensor | None = None,
    max_iter: int = 2500,
    tol: float = 1.0e-6,
    cfl: float = 0.45,
    wall_relax: float = 0.4,
    device: torch.device | None = None,
) -> SecondaryFlowSolution:
    """Solve steady 2D square-duct secondary flow driven by anisotropy tensor b_ij.

    Args:
        b_grid: Anisotropy tensor on cross-section grid, shape (ny, nz, 3, 3).
        k_grid: Turbulent kinetic energy on cross-section grid, shape (ny, nz).
        dy, dz: Uniform cross-sectional grid spacing.
        nu: Molecular kinematic viscosity.
        nu_t_grid: Optional effective turbulent eddy viscosity (ny, nz) treated implicitly
            as part of nu_eff = nu + nu_t (Wu et al. 2018 stabilization).
        max_iter: Maximum pseudo-time iterations.
        tol: Relative vorticity update convergence tolerance.
        cfl: Stability safety factor in (0, 0.9].
        wall_relax: Under-relaxation factor for Thom's no-slip wall vorticity BC.
        device: Torch compute device (defaults to CPU for small 2D grids or provided device).
    """
    dev = device if device is not None else torch.device("cpu")
    dtype = torch.float64

    b_t = torch.as_tensor(b_grid, device=dev, dtype=dtype)
    k_t = torch.as_tensor(k_grid, device=dev, dtype=dtype)
    if b_t.ndim != 4 or b_t.shape[-2:] != (3, 3):
        raise ValueError(f"Expected b_grid shape (ny, nz, 3, 3), got {tuple(b_t.shape)}")
    ny, nz = k_t.shape

    if nu_t_grid is not None:
        nu_eff = nu + torch.as_tensor(nu_t_grid, device=dev, dtype=dtype).clamp_min(0.0)
    else:
        nu_eff = torch.full((ny, nz), float(nu), device=dev, dtype=dtype)

    source = compute_vorticity_source_torch(b_t, k_t, dy=dy, dz=dz)

    # Harmonic/arithmetic face viscosities for conservative diffusion div(nu_eff grad Omega)
    nu_yp = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[2:, 1:-1])
    nu_ym = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[:-2, 1:-1])
    nu_zp = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[1:-1, 2:])
    nu_zm = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[1:-1, :-2])

    omega = torch.zeros((ny, nz), device=dev, dtype=dtype)
    psi = torch.zeros((ny, nz), device=dev, dtype=dtype)
    v_vel = torch.zeros((ny, nz), device=dev, dtype=dtype)
    w_vel = torch.zeros((ny, nz), device=dev, dtype=dtype)

    d_min = min(dy, dz)
    nu_max = float(nu_eff.max().item())
    dt_diff = (d_min * d_min) / (4.0 * max(nu_max, 1e-12))

    # Zero-source short circuit (e.g. pure Boussinesq with V=W=0 -> exact trivial solution)
    if float(source.abs().max().item()) < 1e-15:
        return SecondaryFlowSolution(
            psi=psi.cpu().numpy(),
            omega=omega.cpu().numpy(),
            v_mean=v_vel.cpu().numpy(),
            w_mean=w_vel.cpu().numpy(),
            source=source.cpu().numpy(),
            iterations=0,
            final_rel_change=0.0,
            converged=True,
        )

    converged = False
    rel_change = float("inf")
    it = 0

    for it in range(1, max_iter + 1):
        v_int = v_vel[1:-1, 1:-1]
        w_int = w_vel[1:-1, 1:-1]
        max_vel = float((v_int.abs() + w_int.abs()).max().item())
        dt_adv = d_min / (max_vel + 1e-12)
        dt = cfl * min(dt_diff, dt_adv)

        # 1st-order upwind convection V dOmega/dy + W dOmega/dz
        v_pos = torch.clamp(v_int, min=0.0)
        v_neg = torch.clamp(v_int, max=0.0)
        w_pos = torch.clamp(w_int, min=0.0)
        w_neg = torch.clamp(w_int, max=0.0)

        domega_dy_bwd = (omega[1:-1, 1:-1] - omega[:-2, 1:-1]) / dy
        domega_dy_fwd = (omega[2:, 1:-1] - omega[1:-1, 1:-1]) / dy
        domega_dz_bwd = (omega[1:-1, 1:-1] - omega[1:-1, :-2]) / dz
        domega_dz_fwd = (omega[1:-1, 2:] - omega[1:-1, 1:-1]) / dz

        conv = (
            v_pos * domega_dy_bwd
            + v_neg * domega_dy_fwd
            + w_pos * domega_dz_bwd
            + w_neg * domega_dz_fwd
        )

        # Conservative variable-viscosity diffusion div(nu_eff grad Omega)
        diff_y = (
            nu_yp * (omega[2:, 1:-1] - omega[1:-1, 1:-1])
            - nu_ym * (omega[1:-1, 1:-1] - omega[:-2, 1:-1])
        ) / (dy * dy)
        diff_z = (
            nu_zp * (omega[1:-1, 2:] - omega[1:-1, 1:-1])
            - nu_zm * (omega[1:-1, 1:-1] - omega[1:-1, :-2])
        ) / (dz * dz)

        omega_old_int = omega[1:-1, 1:-1].clone()
        omega[1:-1, 1:-1] = omega_old_int + dt * (diff_y + diff_z - conv + source[1:-1, 1:-1])

        # Exact spectral Poisson solve: nabla^2 Psi = -Omega with Psi = 0 on walls
        psi = solve_poisson_dirichlet_2d(-omega[1:-1, 1:-1], dy=dy, dz=dz)

        # Under-relaxed Thom's 2nd-order no-slip wall vorticity boundary condition
        omega_y0 = -2.0 * psi[1, :] / (dy * dy)
        omega_y1 = -2.0 * psi[-2, :] / (dy * dy)
        omega_z0 = -2.0 * psi[:, 1] / (dz * dz)
        omega_z1 = -2.0 * psi[:, -2] / (dz * dz)

        omega[0, :] = (1.0 - wall_relax) * omega[0, :] + wall_relax * omega_y0
        omega[-1, :] = (1.0 - wall_relax) * omega[-1, :] + wall_relax * omega_y1
        omega[:, 0] = (1.0 - wall_relax) * omega[:, 0] + wall_relax * omega_z0
        omega[:, -1] = (1.0 - wall_relax) * omega[:, -1] + wall_relax * omega_z1

        # Divergence-free secondary velocities: V = dPsi/dz, W = -dPsi/dy (zero on walls)
        v_vel.zero_()
        w_vel.zero_()
        v_vel[1:-1, 1:-1] = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dz)
        w_vel[1:-1, 1:-1] = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dy)

        delta = torch.linalg.norm(omega[1:-1, 1:-1] - omega_old_int)
        denom = torch.linalg.norm(omega[1:-1, 1:-1]).clamp_min(1e-12)
        rel_change = float((delta / denom).item())
        if rel_change < tol and it >= 25:
            converged = True
            break

    return SecondaryFlowSolution(
        psi=psi.cpu().numpy(),
        omega=omega.cpu().numpy(),
        v_mean=v_vel.cpu().numpy(),
        w_mean=w_vel.cpu().numpy(),
        source=source.cpu().numpy(),
        iterations=it,
        final_rel_change=rel_change,
        converged=converged,
    )


def evaluate_aposteriori_duct_flow(
    b_pred_grid: np.ndarray,
    b_ref_grid: np.ndarray,
    b_boussinesq_grid: np.ndarray,
    k_grid: np.ndarray,
    eps_grid: np.ndarray,
    dy: float,
    dz: float,
    nu: float,
    c_mu: float = 0.09,
    max_iter: int = 2500,
    device: torch.device | None = None,
) -> tuple[dict[str, Any], dict[str, SecondaryFlowSolution]]:
    """Run a posteriori RANS secondary-flow propagation for DNS, Boussinesq, and TBNN."""
    nu_t = c_mu * (np.maximum(k_grid, 1e-12) ** 2) / np.maximum(eps_grid, 1e-12)

    sol_ref = solve_duct_secondary_flow(
        b_ref_grid, k_grid, dy=dy, dz=dz, nu=nu, nu_t_grid=nu_t, max_iter=max_iter, device=device
    )
    sol_tbnn = solve_duct_secondary_flow(
        b_pred_grid, k_grid, dy=dy, dz=dz, nu=nu, nu_t_grid=nu_t, max_iter=max_iter, device=device
    )
    sol_bous = solve_duct_secondary_flow(
        b_boussinesq_grid,
        k_grid,
        dy=dy,
        dz=dz,
        nu=nu,
        nu_t_grid=nu_t,
        max_iter=max_iter,
        device=device,
    )

    speed_ref = np.hypot(sol_ref.v_mean, sol_ref.w_mean)
    speed_tbnn = np.hypot(sol_tbnn.v_mean, sol_tbnn.w_mean)
    speed_bous = np.hypot(sol_bous.v_mean, sol_bous.w_mean)

    def _rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
        denom = float(np.linalg.norm(ref))
        return float(np.linalg.norm(pred - ref) / max(denom, 1e-12))

    metrics: dict[str, Any] = {
        "tbnn_v_rel_l2": _rel_l2(sol_tbnn.v_mean, sol_ref.v_mean),
        "tbnn_w_rel_l2": _rel_l2(sol_tbnn.w_mean, sol_ref.w_mean),
        "tbnn_speed_rel_l2": _rel_l2(speed_tbnn, speed_ref),
        "tbnn_psi_rel_l2": _rel_l2(sol_tbnn.psi, sol_ref.psi),
        "boussinesq_speed_rel_l2": _rel_l2(speed_bous, speed_ref),
        "peak_secondary_speed_ref": float(speed_ref.max()),
        "peak_secondary_speed_tbnn": float(speed_tbnn.max()),
        "peak_secondary_speed_boussinesq": float(speed_bous.max()),
        "psi_abs_max_ref": float(np.abs(sol_ref.psi).max()),
        "psi_abs_max_tbnn": float(np.abs(sol_tbnn.psi).max()),
        "psi_abs_max_boussinesq": float(np.abs(sol_bous.psi).max()),
        "solver_converged": {
            "ref": sol_ref.converged,
            "tbnn": sol_tbnn.converged,
            "boussinesq": sol_bous.converged,
        },
        "solver_iterations": {
            "ref": sol_ref.iterations,
            "tbnn": sol_tbnn.iterations,
            "boussinesq": sol_bous.iterations,
        },
    }
    solutions = {"ref": sol_ref, "tbnn": sol_tbnn, "boussinesq": sol_bous}
    return metrics, solutions
