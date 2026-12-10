"""PyTorch 2D square-duct secondary-flow RANS solver (vorticity-streamfunction).

Solves the steady, fully-developed cross-sectional RANS vorticity-streamfunction
equations on (y, z) in [-h, h]^2 using the Wu, Xiao & Paterson (2018) implicit/explicit
Reynolds-stress decomposition (avoiding double counting of the linear eddy viscosity):

    V dOmega/dy + W dOmega/dz = div((nu + nu_t^eff) * grad(Omega)) + S_Omega(b_nonlinear, k)
    nabla^2 Psi = -Omega,       Psi = 0 on walls
    V = dPsi/dz,  W = -dPsi/dy,  V = W = 0 on walls

where the explicit turbulent vorticity source uses ONLY the nonlinear anisotropy b_perp:
    b = b_lin + b_perp,     b_lin = -(nu_t^eff / k) * S
    S_Omega(b_perp, k) = d^2/(dy dz)[2k (b_perp_22 - b_perp_33)]
                       + (d^2/dz^2 - d^2/dy^2)[2k b_perp_23].

When ``b_perp = 0`` (any linear Boussinesq eddy-viscosity model), S_Omega == 0 and the
exact steady solution is V = W = Psi = Omega = 0. An optional ``closure_fn`` enables
full two-way iterative a posteriori coupling where b_perp and nu_t^eff are re-evaluated
from the evolving cross-stream velocity field (V, W).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

ClosureCallback = Callable[
    [torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor | None],
]


@dataclass
class SecondaryFlowSolution:
    """Converged 2D square-duct secondary flow fields and solver diagnostics."""

    psi: np.ndarray  # (ny, nz) cross-sectional streamfunction
    omega: np.ndarray  # (ny, nz) longitudinal vorticity Omega_x
    v_mean: np.ndarray  # (ny, nz) transverse velocity V = dPsi/dz
    w_mean: np.ndarray  # (ny, nz) transverse velocity W = -dPsi/dy
    source: np.ndarray  # (ny, nz) explicit nonlinear vorticity source S_Omega
    iterations: int
    final_rel_change: float  # normalized discrete PDE residual ||R||_2 / ||S||_2
    converged: bool
    final_pde_residual: float = 0.0
    coupled_closure_updates: int = 0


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
    b_nonlinear_grid: torch.Tensor,
    k_grid: torch.Tensor,
    dy: float,
    dz: float,
) -> torch.Tensor:
    """Compute S_Omega = d^2/(dy dz)[2k(b_22 - b_33)] + (d^2/dz^2 - d^2/dy^2)[2k b_23].

    Expects the nonlinear anisotropy tensor ``b_nonlinear_grid`` (or full ``b`` only when
    ``nu_t_grid is None``). Uses 2nd-order central differences on the interior (1:-1, 1:-1)
    and sets wall values to zero (fluctuations vanish at no-slip walls).
    """
    normal_diff = 2.0 * k_grid * (b_nonlinear_grid[:, :, 1, 1] - b_nonlinear_grid[:, :, 2, 2])
    shear_yz = 2.0 * k_grid * b_nonlinear_grid[:, :, 1, 2]

    source = torch.zeros_like(k_grid)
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


def _face_viscosities(
    nu_eff: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nu_yp = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[2:, 1:-1])
    nu_ym = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[:-2, 1:-1])
    nu_zp = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[1:-1, 2:])
    nu_zm = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[1:-1, :-2])
    return nu_yp, nu_ym, nu_zp, nu_zm


def solve_duct_secondary_flow(
    b_grid: np.ndarray | torch.Tensor,
    k_grid: np.ndarray | torch.Tensor,
    dy: float,
    dz: float,
    nu: float,
    nu_t_grid: np.ndarray | torch.Tensor | None = None,
    max_iter: int = 4000,
    tol: float = 1.0e-5,
    cfl: float = 0.45,
    wall_relax: float = 0.4,
    device: torch.device | None = None,
    closure_fn: ClosureCallback | None = None,
    closure_update_every: int = 25,
    check_every: int = 10,
) -> SecondaryFlowSolution:
    """Solve steady 2D square-duct secondary flow driven by nonlinear anisotropy b_perp.

    Args:
        b_grid: Nonlinear anisotropy tensor b_perp on cross-section grid, shape (ny, nz, 3, 3),
            when ``nu_t_grid`` is provided (Wu 2018 implicit/explicit split). Only pass total
            ``b`` when ``nu_t_grid is None`` to avoid double-counting linear eddy viscosity.
        k_grid: Turbulent kinetic energy on cross-section grid, shape (ny, nz).
        dy, dz: Uniform cross-sectional grid spacing.
        nu: Molecular kinematic viscosity.
        nu_t_grid: Optional effective turbulent eddy viscosity (ny, nz) treated implicitly
            in ``nu_eff = nu + nu_t`` (Wu et al. 2018 stabilization).
        max_iter: Maximum pseudo-time iterations.
        tol: Relative discrete steady-state PDE residual tolerance
            ``||div(nu_eff grad Omega) - (V dOmega/dy + W dOmega/dz) + S_Omega||_2 / ||S_Omega||_2``.
        cfl: Stability safety factor in (0, 0.9].
        wall_relax: Under-relaxation factor for Thom's no-slip wall vorticity BC.
        device: Torch compute device. Note: Apple Silicon ``mps`` does not support ``float64``;
            when ``device.type == "mps"``, this solver automatically falls back to CPU in
            ``float64`` to preserve ``< 1e-13`` spectral DST-I precision.
        closure_fn: Optional callable ``(v_vel, w_vel) -> (b_perp_grid, nu_t_grid)`` for
            two-way iterative a posteriori coupling where the closure is re-evaluated as
            secondary velocities (V, W) evolve.
        closure_update_every: Iteration cadence for invoking ``closure_fn``.
        check_every: Iteration cadence for host-side convergence checks (reduces GPU syncs).

    Notes:
        Uses the standard isotropic eddy-diffusivity vorticity transport approximation
        ``div(nu_eff grad Omega_x)``, omitting higher-order cross-derivatives of spatially
        varying ``nu_eff`` from ``curl(div(2 nu_eff S))``.
    """
    dev = device if device is not None else torch.device("cpu")
    if dev.type == "mps":
        # Apple Metal (MPS) lacks float64 support; run exact float64 DST-I solver on CPU.
        dev = torch.device("cpu")
    dtype = torch.float64

    b_t = torch.as_tensor(b_grid, device=dev, dtype=dtype)
    k_t = torch.as_tensor(k_grid, device=dev, dtype=dtype)
    if b_t.ndim != 4 or b_t.shape[-2:] != (3, 3):
        raise ValueError(f"Expected b_grid shape (ny, nz, 3, 3), got {tuple(b_t.shape)}")
    ny, nz = k_t.shape

    if nu_t_grid is not None:
        nu_eff = float(nu) + torch.as_tensor(nu_t_grid, device=dev, dtype=dtype).clamp_min(0.0)
    else:
        nu_eff = torch.full((ny, nz), float(nu), device=dev, dtype=dtype)

    source = compute_vorticity_source_torch(b_t, k_t, dy=dy, dz=dz)
    nu_yp, nu_ym, nu_zp, nu_zm = _face_viscosities(nu_eff)

    omega = torch.zeros((ny, nz), device=dev, dtype=dtype)
    psi = torch.zeros((ny, nz), device=dev, dtype=dtype)
    v_vel = torch.zeros((ny, nz), device=dev, dtype=dtype)
    w_vel = torch.zeros((ny, nz), device=dev, dtype=dtype)

    d_min = min(dy, dz)
    dt_diff_t = (d_min * d_min) / (4.0 * nu_eff.max().clamp_min(1e-12))

    # Zero-source short circuit (e.g., pure linear Boussinesq with b_perp == 0 -> exact V=W=0)
    if closure_fn is None and float(source.abs().max().item()) < 1e-15:
        return SecondaryFlowSolution(
            psi=psi.cpu().numpy(),
            omega=omega.cpu().numpy(),
            v_mean=v_vel.cpu().numpy(),
            w_mean=w_vel.cpu().numpy(),
            source=source.cpu().numpy(),
            iterations=0,
            final_rel_change=0.0,
            converged=True,
            final_pde_residual=0.0,
            coupled_closure_updates=0,
        )

    converged = False
    rel_residual = float("inf")
    it = 0
    closure_updates = 0
    src_norm = float(torch.linalg.norm(source[1:-1, 1:-1]).item())
    check_cadence = max(int(check_every), 1)

    for it in range(1, max_iter + 1):
        if closure_fn is not None and it > 1 and (it - 1) % max(closure_update_every, 1) == 0:
            b_new, nu_t_new = closure_fn(v_vel, w_vel)
            b_t = b_new.to(device=dev, dtype=dtype)
            source = compute_vorticity_source_torch(b_t, k_t, dy=dy, dz=dz)
            src_norm = float(torch.linalg.norm(source[1:-1, 1:-1]).item())
            if nu_t_new is not None:
                nu_eff = float(nu) + nu_t_new.to(device=dev, dtype=dtype).clamp_min(0.0)
                nu_yp, nu_ym, nu_zp, nu_zm = _face_viscosities(nu_eff)
                dt_diff_t = (d_min * d_min) / (4.0 * nu_eff.max().clamp_min(1e-12))
            closure_updates += 1

        v_int = v_vel[1:-1, 1:-1]
        w_int = w_vel[1:-1, 1:-1]
        # Compute adaptive pseudo-time step entirely on-device (no per-step GPU->CPU sync)
        dt_adv_t = d_min / ((v_int.abs() + w_int.abs()).max() + 1e-12)
        dt = cfl * torch.minimum(dt_diff_t, dt_adv_t)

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

        rhs = diff_y + diff_z - conv + source[1:-1, 1:-1]
        omega[1:-1, 1:-1] = omega[1:-1, 1:-1] + dt * rhs

        # Exact spectral Poisson solve: nabla^2 Psi = -Omega with Psi = 0 on walls
        psi = solve_poisson_dirichlet_2d(-omega[1:-1, 1:-1], dy=dy, dz=dz)

        # Under-relaxed Thom's 2nd-order no-slip wall vorticity boundary condition
        omega_y0 = -2.0 * psi[1, :] / (dy * dy)
        omega_y1 = -2.0 * psi[-2, :] / (dy * dy)
        omega_z0 = -2.0 * psi[:, 1] / (dz * dz)
        omega_z1 = -2.0 * psi[:, -2] / (dz * dz)

        should_check = (it % check_cadence == 0) or (it == max_iter) or (it == 25)
        wall_err_t: torch.Tensor | None = None
        wall_scale_t: torch.Tensor | None = None
        if should_check:
            wall_err_t = torch.stack(
                [
                    torch.linalg.norm(omega_y0 - omega[0, :]),
                    torch.linalg.norm(omega_y1 - omega[-1, :]),
                    torch.linalg.norm(omega_z0 - omega[:, 0]),
                    torch.linalg.norm(omega_z1 - omega[:, -1]),
                ]
            ).max()
            wall_scale_t = torch.stack(
                [
                    torch.linalg.norm(omega_y0),
                    torch.linalg.norm(omega_y1),
                    torch.linalg.norm(omega_z0),
                    torch.linalg.norm(omega_z1),
                ]
            ).max().clamp_min(1e-12)

        omega[0, :] = (1.0 - wall_relax) * omega[0, :] + wall_relax * omega_y0
        omega[-1, :] = (1.0 - wall_relax) * omega[-1, :] + wall_relax * omega_y1
        omega[:, 0] = (1.0 - wall_relax) * omega[:, 0] + wall_relax * omega_z0
        omega[:, -1] = (1.0 - wall_relax) * omega[:, -1] + wall_relax * omega_z1

        # Divergence-free secondary velocities: V = dPsi/dz, W = -dPsi/dy (zero on walls)
        v_vel.zero_()
        w_vel.zero_()
        v_vel[1:-1, 1:-1] = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dz)
        w_vel[1:-1, 1:-1] = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dy)

        # True discrete steady-state PDE residual (dt-independent), synced in a single batched transfer
        if should_check:
            assert wall_err_t is not None and wall_scale_t is not None
            rhs_norm_t = torch.linalg.norm(rhs)
            wall_err_v, wall_scale_v, rhs_norm = torch.stack(
                [wall_err_t, wall_scale_t, rhs_norm_t]
            ).tolist()
            wall_rel = wall_err_v / wall_scale_v
            rel_residual = rhs_norm / max(src_norm, 1e-12)
            if src_norm < 1e-15 and rhs_norm < 1e-15:
                rel_residual = 0.0
                converged = True
                break
            if rel_residual < tol and wall_rel < max(tol * 10.0, 1e-4) and it >= 25:
                converged = True
                break

    return SecondaryFlowSolution(
        psi=psi.cpu().numpy(),
        omega=omega.cpu().numpy(),
        v_mean=v_vel.cpu().numpy(),
        w_mean=w_vel.cpu().numpy(),
        source=source.cpu().numpy(),
        iterations=it,
        final_rel_change=rel_residual,
        converged=converged,
        final_pde_residual=rel_residual,
        coupled_closure_updates=closure_updates,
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
    max_iter: int = 4000,
    device: torch.device | None = None,
    b_nonlinear_pred_grid: np.ndarray | None = None,
    nu_t_pred_grid: np.ndarray | None = None,
    b_nonlinear_ref_grid: np.ndarray | None = None,
    nu_t_ref_grid: np.ndarray | None = None,
    closure_fn: ClosureCallback | None = None,
) -> tuple[dict[str, Any], dict[str, SecondaryFlowSolution]]:
    """Run Wu (2018/2019) implicit/explicit secondary-flow RANS evaluation for Ref, Boussinesq, TBNN.

    Avoids double-counting linear eddy viscosity and guarantees consistent reference diffusion:
      - Reference: implicit ``nu_t_ref`` (optimal ``nu_t*(b_ref)`` when provided via
        ``nu_t_ref_grid`` / ``b_nonlinear_ref_grid``, else ``C_mu * k^2 / eps``) + explicit
        ``b_perp_ref``.
      - Boussinesq: implicit ``nu_t_bous = C_mu * k^2 / eps`` + explicit ``b_perp_bous = 0``
        (exact V = W = 0).
      - TBNN: implicit ``nu_t_pred`` (or ``nu_t_ref``) + explicit ``b_perp_pred``
        (``b_nonlinear_pred_grid`` when provided, else ``b_pred - b_bous``).
    """
    nu_t_bous = c_mu * (np.maximum(k_grid, 1e-12) ** 2) / np.maximum(eps_grid, 1e-12)
    if b_nonlinear_ref_grid is not None and nu_t_ref_grid is not None:
        b_perp_ref = b_nonlinear_ref_grid
        nu_t_ref = nu_t_ref_grid
    else:
        b_perp_ref = b_ref_grid - b_boussinesq_grid
        nu_t_ref = nu_t_bous

    b_perp_bous = np.zeros_like(b_boussinesq_grid)
    if b_nonlinear_pred_grid is not None:
        b_perp_tbnn = b_nonlinear_pred_grid
        nu_t_tbnn = nu_t_pred_grid if nu_t_pred_grid is not None else nu_t_ref
    else:
        b_perp_tbnn = b_pred_grid - b_boussinesq_grid
        nu_t_tbnn = nu_t_ref

    sol_ref = solve_duct_secondary_flow(
        b_perp_ref, k_grid, dy=dy, dz=dz, nu=nu, nu_t_grid=nu_t_ref, max_iter=max_iter, device=device
    )
    sol_tbnn_oneway = solve_duct_secondary_flow(
        b_perp_tbnn,
        k_grid,
        dy=dy,
        dz=dz,
        nu=nu,
        nu_t_grid=nu_t_tbnn,
        max_iter=max_iter,
        device=device,
        closure_fn=None,
    )
    if closure_fn is not None:
        sol_tbnn = solve_duct_secondary_flow(
            b_perp_tbnn,
            k_grid,
            dy=dy,
            dz=dz,
            nu=nu,
            nu_t_grid=nu_t_tbnn,
            max_iter=max_iter,
            device=device,
            closure_fn=closure_fn,
        )
    else:
        sol_tbnn = sol_tbnn_oneway
    sol_bous = solve_duct_secondary_flow(
        b_perp_bous,
        k_grid,
        dy=dy,
        dz=dz,
        nu=nu,
        nu_t_grid=nu_t_bous,
        max_iter=max_iter,
        device=device,
    )

    speed_ref = np.hypot(sol_ref.v_mean, sol_ref.w_mean)
    speed_tbnn = np.hypot(sol_tbnn.v_mean, sol_tbnn.w_mean)
    speed_tbnn_oneway = np.hypot(sol_tbnn_oneway.v_mean, sol_tbnn_oneway.w_mean)
    speed_bous = np.hypot(sol_bous.v_mean, sol_bous.w_mean)

    def _rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
        denom = float(np.linalg.norm(ref))
        return float(np.linalg.norm(pred - ref) / max(denom, 1e-12))

    metrics: dict[str, Any] = {
        "coupling_mode": "two_way_coupled" if closure_fn is not None else "wu2018_implicit_explicit",
        "tbnn_v_rel_l2": _rel_l2(sol_tbnn.v_mean, sol_ref.v_mean),
        "tbnn_w_rel_l2": _rel_l2(sol_tbnn.w_mean, sol_ref.w_mean),
        "tbnn_speed_rel_l2": _rel_l2(speed_tbnn, speed_ref),
        "tbnn_psi_rel_l2": _rel_l2(sol_tbnn.psi, sol_ref.psi),
        "tbnn_oneway_speed_rel_l2": _rel_l2(speed_tbnn_oneway, speed_ref),
        "tbnn_oneway_psi_rel_l2": _rel_l2(sol_tbnn_oneway.psi, sol_ref.psi),
        "boussinesq_speed_rel_l2": _rel_l2(speed_bous, speed_ref),
        "peak_secondary_speed_ref": float(speed_ref.max()),
        "peak_secondary_speed_tbnn": float(speed_tbnn.max()),
        "peak_secondary_speed_tbnn_oneway": float(speed_tbnn_oneway.max()),
        "peak_secondary_speed_boussinesq": float(speed_bous.max()),
        "psi_abs_max_ref": float(np.abs(sol_ref.psi).max()),
        "psi_abs_max_tbnn": float(np.abs(sol_tbnn.psi).max()),
        "psi_abs_max_boussinesq": float(np.abs(sol_bous.psi).max()),
        "solver_converged": {
            "ref": sol_ref.converged,
            "tbnn": sol_tbnn.converged,
            "tbnn_oneway": sol_tbnn_oneway.converged,
            "boussinesq": sol_bous.converged,
        },
        "solver_iterations": {
            "ref": sol_ref.iterations,
            "tbnn": sol_tbnn.iterations,
            "tbnn_oneway": sol_tbnn_oneway.iterations,
            "boussinesq": sol_bous.iterations,
        },
        "solver_pde_residual": {
            "ref": sol_ref.final_pde_residual,
            "tbnn": sol_tbnn.final_pde_residual,
            "tbnn_oneway": sol_tbnn_oneway.final_pde_residual,
            "boussinesq": sol_bous.final_pde_residual,
        },
    }
    solutions = {
        "ref": sol_ref,
        "tbnn": sol_tbnn,
        "tbnn_oneway": sol_tbnn_oneway,
        "boussinesq": sol_bous,
    }
    return metrics, solutions
