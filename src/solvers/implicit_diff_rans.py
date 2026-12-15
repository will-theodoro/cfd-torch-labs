"""Gen-5 Differentiable 2D Square-Duct RANS with O(1)-VRAM Implicit Fixed-Point Adjoint.

Implements ``DifferentiableDuctRANS(torch.autograd.Function)`` using the Implicit Function
Theorem at the converged steady-state fixed point ``u* = (psi*, omega*) = F(u*, theta)``:
  - **Forward (O(1) VRAM):** runs ``solve_duct_secondary_flow`` under ``torch.no_grad()``
    until steady-state convergence without retaining the unrolled iteration tape.
  - **Backward (O(1) VRAM):** evaluates a single differentiable fixed-point step
    ``u_1 = F(u*, theta)`` and solves the discrete adjoint linear system
    ``(I - J_F^T) v = grad_{u*} L`` via damped fixed-point iteration using
    ``torch.autograd.grad``, then computes ``dL/dtheta = (dF/dtheta)^T v`` in one VJP.

Canonical coupling regime (PHYSICS_RULES.md §1 & §8): ``semi-coupled`` (updates transverse
momentum ``(Psi, Omega_x, V, W)`` coupled to the closure while keeping streamwise ``U`` and
turbulent scales ``(k, epsilon)`` frozen).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
from torch.nn import functional as F

from src.solvers.duct_secondary_rans import (
    _diff1_nonuniform_axis0,
    _diff1_nonuniform_axis1,
    _diff2_nonuniform_axis0_int,
    _face_viscosities,
    exact_variable_viscosity_curl_2d,
    solve_duct_secondary_flow,
    solve_poisson_dirichlet_2d,
)

CouplingRegime = Literal["frozen-RANS", "semi-coupled", "full-coupled-RANS"]
CANONICAL_IMPLICIT_RANS_COUPLING: CouplingRegime = "semi-coupled"


def velocities_from_streamfunction(
    psi: torch.Tensor,
    dy: float,
    dz: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable divergence-free secondary velocities V = dPsi/dz, W = -dPsi/dy (zero on walls)."""
    v_int = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dz)
    w_int = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dy)
    v_vel = F.pad(v_int, (1, 1, 1, 1))
    w_vel = F.pad(w_int, (1, 1, 1, 1))
    return v_vel, w_vel


def _compute_vorticity_source_functional(
    b_nonlinear_grid: torch.Tensor,
    k_grid: torch.Tensor,
    dy: float,
    dz: float,
) -> torch.Tensor:
    """Out-of-place differentiable S_Omega = d^2/(dy dz)[2k(b_22-b_33)] + (d^2/dz^2 - d^2/dy^2)[2k b_23]."""
    normal_diff = 2.0 * k_grid * (b_nonlinear_grid[:, :, 1, 1] - b_nonlinear_grid[:, :, 2, 2])
    shear_yz = 2.0 * k_grid * b_nonlinear_grid[:, :, 1, 2]

    d2_dydz = (
        normal_diff[2:, 2:]
        - normal_diff[2:, :-2]
        - normal_diff[:-2, 2:]
        + normal_diff[:-2, :-2]
    ) / (4.0 * dy * dz)
    d2_dy2 = (shear_yz[2:, 1:-1] - 2.0 * shear_yz[1:-1, 1:-1] + shear_yz[:-2, 1:-1]) / (dy * dy)
    d2_dz2 = (shear_yz[1:-1, 2:] - 2.0 * shear_yz[1:-1, 1:-1] + shear_yz[1:-1, :-2]) / (dz * dz)
    return F.pad(d2_dydz + (d2_dz2 - d2_dy2), (1, 1, 1, 1))


def _assemble_omega_out_of_place(
    omega_int_new: torch.Tensor,
    omega_old: torch.Tensor,
    psi_new: torch.Tensor,
    *,
    dy: float,
    dz: float,
    wall_relax: float,
) -> torch.Tensor:
    """Assemble updated vorticity grid with Thom's under-relaxed wall BCs purely out-of-place."""
    # Wall vorticity updates (interior wall segments along z=0, z=L and full y=0, y=L rows)
    omega_y0 = (1.0 - wall_relax) * omega_old[0, :] + wall_relax * (-2.0 * psi_new[1, :] / (dy * dy))
    omega_y1 = (1.0 - wall_relax) * omega_old[-1, :] + wall_relax * (-2.0 * psi_new[-2, :] / (dy * dy))
    omega_z0 = (1.0 - wall_relax) * omega_old[1:-1, 0] + wall_relax * (
        -2.0 * psi_new[1:-1, 1] / (dz * dz)
    )
    omega_z1 = (1.0 - wall_relax) * omega_old[1:-1, -1] + wall_relax * (
        -2.0 * psi_new[1:-1, -2] / (dz * dz)
    )
    mid = torch.cat([omega_z0.unsqueeze(1), omega_int_new, omega_z1.unsqueeze(1)], dim=1)
    return torch.cat([omega_y0.unsqueeze(0), mid, omega_y1.unsqueeze(0)], dim=0)


def _compute_stable_dt(
    v_vel: torch.Tensor,
    w_vel: torch.Tensor,
    nu_eff: torch.Tensor,
    *,
    dy: float,
    dz: float,
    cfl: float,
    include_variable_nu_curl: bool,
) -> torch.Tensor:
    """Compute detached stable pseudo-time step matching solve_duct_secondary_flow."""
    with torch.no_grad():
        ny, nz = nu_eff.shape
        y_u = torch.arange(ny, device=nu_eff.device, dtype=nu_eff.dtype) * float(dy)
        z_u = torch.arange(nz, device=nu_eff.device, dtype=nu_eff.dtype) * float(dz)
        d_min = min(dy, dz)
        dt_diff = (d_min * d_min) / (4.0 * nu_eff.max().clamp_min(1e-12))
        if include_variable_nu_curl and float((nu_eff.max() - nu_eff.min()).item()) > 1e-14:
            nu_y = _diff1_nonuniform_axis0(nu_eff, y_u)[1:-1, 1:-1]
            nu_z = _diff1_nonuniform_axis1(nu_eff, z_u)[1:-1, 1:-1]
            grad_nu_max = (nu_y.abs() + nu_z.abs()).max().clamp_min(1e-12)
            dt_g = 0.5 * d_min / grad_nu_max
            dt_diff = torch.minimum(dt_diff, dt_g)
        v_int = v_vel[1:-1, 1:-1]
        w_int = w_vel[1:-1, 1:-1]
        dt_adv = d_min / ((v_int.abs() + w_int.abs()).max() + 1e-12)
        return float(cfl) * torch.minimum(dt_diff, dt_adv)


def duct_rans_fixed_point_step(
    psi: torch.Tensor,
    omega: torch.Tensor,
    b_grid: torch.Tensor,
    k_grid: torch.Tensor,
    nu_t_grid: torch.Tensor | None,
    *,
    dy: float,
    dz: float,
    nu: float,
    dt: torch.Tensor | float,
    wall_relax: float = 0.4,
    include_variable_nu_curl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single differentiable out-of-place fixed-point step u_next = F(u, b, nu_t)."""
    ny, nz = k_grid.shape
    dev = k_grid.device
    dtype = k_grid.dtype

    v_vel, w_vel = velocities_from_streamfunction(psi, dy=dy, dz=dz)
    v_int = v_vel[1:-1, 1:-1]
    w_int = w_vel[1:-1, 1:-1]

    if nu_t_grid is not None:
        nu_eff = float(nu) + nu_t_grid.clamp_min(0.0)
    else:
        nu_eff = torch.full((ny, nz), float(nu), device=dev, dtype=dtype)

    source = _compute_vorticity_source_functional(b_grid, k_grid, dy=dy, dz=dz)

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

    if include_variable_nu_curl and nu_t_grid is not None:
        y_u = torch.arange(ny, device=dev, dtype=dtype) * float(dy)
        z_u = torch.arange(nz, device=dev, dtype=dtype) * float(dz)
        # Keep nu_derivs differentiable w.r.t. nu_t_grid even when nu_t is spatially constant
        nu_y = _diff1_nonuniform_axis0(nu_eff, y_u)[1:-1, 1:-1]
        nu_z = _diff1_nonuniform_axis1(nu_eff, z_u)[1:-1, 1:-1]
        nu_yy = _diff2_nonuniform_axis0_int(nu_eff, y_u)[:, 1:-1]
        nu_zz = _diff2_nonuniform_axis0_int(nu_eff.T, z_u).T[1:-1, :]
        nu_yz = _diff1_nonuniform_axis1(_diff1_nonuniform_axis0(nu_eff, y_u), z_u)[1:-1, 1:-1]
        diff_term = exact_variable_viscosity_curl_2d(
            nu_eff,
            omega,
            v_vel,
            w_vel,
            y_u,
            z_u,
            nu_derivs=(nu_y, nu_z, nu_yy, nu_zz, nu_yz),
        )
    else:
        nu_yp, nu_ym, nu_zp, nu_zm = _face_viscosities(nu_eff)
        diff_y = (
            nu_yp * (omega[2:, 1:-1] - omega[1:-1, 1:-1])
            - nu_ym * (omega[1:-1, 1:-1] - omega[:-2, 1:-1])
        ) / (dy * dy)
        diff_z = (
            nu_zp * (omega[1:-1, 2:] - omega[1:-1, 1:-1])
            - nu_zm * (omega[1:-1, 1:-1] - omega[1:-1, :-2])
        ) / (dz * dz)
        diff_term = diff_y + diff_z

    rhs = diff_term - conv + source[1:-1, 1:-1]
    omega_int_new = omega[1:-1, 1:-1] + dt * rhs
    psi_new = solve_poisson_dirichlet_2d(-omega_int_new, dy=dy, dz=dz)
    omega_new = _assemble_omega_out_of_place(
        omega_int_new, omega, psi_new, dy=dy, dz=dz, wall_relax=wall_relax
    )
    return psi_new, omega_new


class DifferentiableDuctRANS(torch.autograd.Function):
    """O(1)-VRAM implicit fixed-point differentiable 2D square-duct RANS solver."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        b_grid: torch.Tensor,
        k_grid: torch.Tensor,
        nu_t_grid: torch.Tensor | None,
        dy: float,
        dz: float,
        nu: float,
        max_iter: int = 4000,
        tol: float = 1.0e-7,
        cfl: float = 0.45,
        wall_relax: float = 0.4,
        include_variable_nu_curl: bool = True,
        adjoint_max_iter: int = 4000,
        adjoint_tol: float = 1.0e-8,
        adjoint_damping: float = 0.85,
        check_every: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_device = b_grid.device
        orig_dtype = b_grid.dtype
        work_device = torch.device("cpu") if orig_device.type == "mps" else orig_device
        work_dtype = torch.float64

        with torch.no_grad():
            b_work = b_grid.detach().to(device=work_device, dtype=work_dtype)
            k_work = k_grid.detach().to(device=work_device, dtype=work_dtype)
            nu_t_work = (
                nu_t_grid.detach().to(device=work_device, dtype=work_dtype)
                if nu_t_grid is not None
                else None
            )

            sol = solve_duct_secondary_flow(
                b_grid=b_work,
                k_grid=k_work,
                dy=float(dy),
                dz=float(dz),
                nu=float(nu),
                nu_t_grid=nu_t_work,
                max_iter=int(max_iter),
                tol=float(tol),
                cfl=float(cfl),
                wall_relax=float(wall_relax),
                device=work_device,
                closure_fn=None,
                include_variable_nu_curl=bool(include_variable_nu_curl),
                check_every=int(check_every),
            )
            psi_star = torch.tensor(sol.psi, device=work_device, dtype=work_dtype)
            omega_star = torch.tensor(sol.omega, device=work_device, dtype=work_dtype)
            v_star, w_star = velocities_from_streamfunction(psi_star, dy=float(dy), dz=float(dz))
            nu_eff = (
                float(nu) + nu_t_work.clamp_min(0.0)
                if nu_t_work is not None
                else torch.full_like(k_work, float(nu))
            )
            dt_fixed = _compute_stable_dt(
                v_star,
                w_star,
                nu_eff,
                dy=float(dy),
                dz=float(dz),
                cfl=float(cfl),
                include_variable_nu_curl=bool(include_variable_nu_curl),
            )

        # Save ONLY converged fixed-point tensors (strictly O(1) memory w.r.t. max_iter)
        nu_t_saved = nu_t_work if nu_t_work is not None else torch.empty(0, device=work_device, dtype=work_dtype)
        ctx.save_for_backward(psi_star, omega_star, b_work, k_work, nu_t_saved, dt_fixed)
        ctx.has_nu_t = nu_t_work is not None  # type: ignore[attr-defined]
        ctx.dy = float(dy)  # type: ignore[attr-defined]
        ctx.dz = float(dz)  # type: ignore[attr-defined]
        ctx.nu = float(nu)  # type: ignore[attr-defined]
        ctx.wall_relax = float(wall_relax)  # type: ignore[attr-defined]
        ctx.include_variable_nu_curl = bool(include_variable_nu_curl)  # type: ignore[attr-defined]
        ctx.adjoint_max_iter = int(adjoint_max_iter)  # type: ignore[attr-defined]
        ctx.adjoint_tol = float(adjoint_tol)  # type: ignore[attr-defined]
        ctx.adjoint_damping = float(adjoint_damping)  # type: ignore[attr-defined]
        ctx.check_every = max(int(check_every), 1)  # type: ignore[attr-defined]
        ctx.orig_device = orig_device  # type: ignore[attr-defined]
        ctx.orig_dtype = orig_dtype  # type: ignore[attr-defined]

        return (
            psi_star.to(device=orig_device, dtype=orig_dtype),
            omega_star.to(device=orig_device, dtype=orig_dtype),
        )

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_psi: torch.Tensor | None,
        grad_omega: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        psi_star, omega_star, b_work, k_work, nu_t_saved, dt_fixed = ctx.saved_tensors  # type: ignore[attr-defined]
        has_nu_t: bool = ctx.has_nu_t  # type: ignore[attr-defined]
        work_device = psi_star.device
        work_dtype = psi_star.dtype

        need_b = bool(ctx.needs_input_grad[0])
        need_k = bool(ctx.needs_input_grad[1])
        need_nu_t = bool(has_nu_t and ctx.needs_input_grad[2])

        g_psi = (
            grad_psi.detach().to(device=work_device, dtype=work_dtype)
            if grad_psi is not None
            else torch.zeros_like(psi_star)
        )
        g_omega = (
            grad_omega.detach().to(device=work_device, dtype=work_dtype)
            if grad_omega is not None
            else torch.zeros_like(omega_star)
        )

        g_norm = float(torch.hypot(torch.linalg.norm(g_psi), torch.linalg.norm(g_omega)).item())
        if g_norm == 0.0 or not (need_b or need_k or need_nu_t):
            zeros_b = torch.zeros_like(b_work).to(ctx.orig_device, ctx.orig_dtype) if need_b else None  # type: ignore[attr-defined]
            zeros_k = torch.zeros_like(k_work).to(ctx.orig_device, ctx.orig_dtype) if need_k else None  # type: ignore[attr-defined]
            zeros_n = (
                torch.zeros_like(nu_t_saved).to(ctx.orig_device, ctx.orig_dtype)  # type: ignore[attr-defined]
                if need_nu_t
                else None
            )
            return (zeros_b, zeros_k, zeros_n) + (None,) * 12

        # Build ONE single differentiable fixed-point step u_1 = F(u*, theta) -> O(1) memory
        with torch.enable_grad():
            psi_leaf = psi_star.detach().requires_grad_(True)
            omega_leaf = omega_star.detach().requires_grad_(True)
            b_leaf = b_work.detach().requires_grad_(need_b)
            k_leaf = k_work.detach().requires_grad_(need_k)
            nu_t_leaf = nu_t_saved.detach().requires_grad_(need_nu_t) if has_nu_t else None

            psi_1, omega_1 = duct_rans_fixed_point_step(
                psi_leaf,
                omega_leaf,
                b_leaf,
                k_leaf,
                nu_t_leaf,
                dy=ctx.dy,  # type: ignore[attr-defined]
                dz=ctx.dz,  # type: ignore[attr-defined]
                nu=ctx.nu,  # type: ignore[attr-defined]
                dt=dt_fixed,
                wall_relax=ctx.wall_relax,  # type: ignore[attr-defined]
                include_variable_nu_curl=ctx.include_variable_nu_curl,  # type: ignore[attr-defined]
            )

            # Damped fixed-point adjoint solve for (I - J_F^T) v = g
            v_psi = g_psi.clone()
            v_omega = g_omega.clone()
            damping = float(min(max(ctx.adjoint_damping, 0.05), 1.0))  # type: ignore[attr-defined]
            adj_tol = float(ctx.adjoint_tol)  # type: ignore[attr-defined]
            check_cadence = int(ctx.check_every)  # type: ignore[attr-defined]
            max_adj = int(ctx.adjoint_max_iter)  # type: ignore[attr-defined]

            for it in range(1, max_adj + 1):
                jt_psi, jt_omega = torch.autograd.grad(
                    outputs=(psi_1, omega_1),
                    inputs=(psi_leaf, omega_leaf),
                    grad_outputs=(v_psi, v_omega),
                    retain_graph=True,
                )
                r_psi = g_psi + jt_psi - v_psi
                r_omega = g_omega + jt_omega - v_omega
                v_psi = v_psi + damping * r_psi
                v_omega = v_omega + damping * r_omega

                if it % check_cadence == 0 or it == max_adj:
                    res = float(
                        torch.hypot(torch.linalg.norm(r_psi), torch.linalg.norm(r_omega)).item()
                    )
                    if not math.isfinite(res):
                        break
                    if (res / max(g_norm, 1e-12)) < adj_tol:
                        break

            # Single VJP from converged adjoint v to differentiable inputs theta
            req_inputs: list[torch.Tensor] = []
            req_keys: list[str] = []
            if need_b:
                req_inputs.append(b_leaf)
                req_keys.append("b")
            if need_k:
                req_inputs.append(k_leaf)
                req_keys.append("k")
            if need_nu_t and nu_t_leaf is not None:
                req_inputs.append(nu_t_leaf)
                req_keys.append("nu_t")

            grads_out = torch.autograd.grad(
                outputs=(psi_1, omega_1),
                inputs=req_inputs,
                grad_outputs=(v_psi, v_omega),
                retain_graph=False,
                allow_unused=True,
            )

        grad_map: dict[str, torch.Tensor | None] = dict(zip(req_keys, grads_out, strict=True))
        orig_device = ctx.orig_device  # type: ignore[attr-defined]
        orig_dtype = ctx.orig_dtype  # type: ignore[attr-defined]

        grad_b = (
            grad_map["b"].to(device=orig_device, dtype=orig_dtype)
            if (need_b and grad_map.get("b") is not None)
            else (torch.zeros_like(b_work).to(orig_device, orig_dtype) if need_b else None)
        )
        grad_k = (
            grad_map["k"].to(device=orig_device, dtype=orig_dtype)
            if (need_k and grad_map.get("k") is not None)
            else (torch.zeros_like(k_work).to(orig_device, orig_dtype) if need_k else None)
        )
        grad_nu_t = (
            grad_map["nu_t"].to(device=orig_device, dtype=orig_dtype)
            if (need_nu_t and grad_map.get("nu_t") is not None)
            else (torch.zeros_like(nu_t_saved).to(orig_device, orig_dtype) if need_nu_t else None)
        )

        return (grad_b, grad_k, grad_nu_t) + (None,) * 12


def solve_differentiable_duct_rans(
    b_grid: torch.Tensor,
    k_grid: torch.Tensor,
    dy: float,
    dz: float,
    nu: float,
    nu_t_grid: torch.Tensor | None = None,
    *,
    max_iter: int = 4000,
    tol: float = 1.0e-7,
    cfl: float = 0.45,
    wall_relax: float = 0.4,
    include_variable_nu_curl: bool = True,
    adjoint_max_iter: int = 4000,
    adjoint_tol: float = 1.0e-8,
    adjoint_damping: float = 0.85,
    check_every: int = 10,
) -> dict[str, Any]:
    """Solve 2D square-duct RANS with O(1)-VRAM implicit differentiation and canonical metadata.

    Returns a dictionary containing differentiable ``psi``, ``omega``, ``v_mean``, ``w_mean``
    tensors plus the canonical coupling regime label (``"semi-coupled"``).
    """
    psi, omega = DifferentiableDuctRANS.apply(
        b_grid,
        k_grid,
        nu_t_grid,
        float(dy),
        float(dz),
        float(nu),
        int(max_iter),
        float(tol),
        float(cfl),
        float(wall_relax),
        bool(include_variable_nu_curl),
        int(adjoint_max_iter),
        float(adjoint_tol),
        float(adjoint_damping),
        int(check_every),
    )
    v_mean, w_mean = velocities_from_streamfunction(psi, dy=float(dy), dz=float(dz))
    return {
        "psi": psi,
        "omega": omega,
        "v_mean": v_mean,
        "w_mean": w_mean,
        "coupling_regime": CANONICAL_IMPLICIT_RANS_COUPLING,
    }
