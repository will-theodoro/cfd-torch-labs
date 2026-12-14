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
    diverged: bool = False
    termination_reason: str = "max_iter"


def compute_grid_convergence_index(
    f_fine: float,
    f_medium: float,
    f_coarse: float,
    r21: float = 2.0,
    r32: float = 2.0,
    safety_factor: float = 1.25,
) -> dict[str, float]:
    """Compute Roache (1994) observed convergence order and Grid Convergence Index (GCI).

    Args:
        f_fine, f_medium, f_coarse: Scalar solution metric (e.g. peak speed or L2 norm)
            on fine (1), medium (2), and coarse (3) systematically refined meshes.
        r21: Grid refinement ratio h_medium / h_fine (> 1).
        r32: Grid refinement ratio h_coarse / h_medium (> 1).
        safety_factor: Roache safety factor (1.25 recommended for >= 3 grids).

    Returns:
        Dictionary with observed order ``p_obs``, Richardson extrapolated value
        ``f_extrapolated``, ``gci_fine_pct``, ``gci_medium_pct``, and
        ``asymptotic_ratio`` (close to 1.0 in the asymptotic range).
    """
    eps21 = f_medium - f_fine
    eps32 = f_coarse - f_medium
    if abs(eps21) < 1e-15 or abs(eps32) < 1e-15 or eps21 * eps32 <= 0.0:
        return {
            "p_obs": float("nan"),
            "f_extrapolated": float(f_fine),
            "gci_fine_pct": 0.0 if abs(eps21) < 1e-15 else float("nan"),
            "gci_medium_pct": float("nan"),
            "asymptotic_ratio": float("nan"),
        }

    # Fixed-point solve for generalized refinement ratios (exact closed form when r21 == r32)
    p = abs(math.log(abs(eps32 / eps21)) / math.log(r21))
    if abs(r21 - r32) > 1e-9:
        s = 1.0 if (eps32 / eps21) > 0.0 else -1.0
        for _ in range(40):
            q = math.log((r21**p - s) / (r32**p - s))
            p_new = abs(math.log(abs(eps32 / eps21)) + q) / math.log(r21)
            if abs(p_new - p) < 1e-12:
                p = p_new
                break
            p = 0.5 * p + 0.5 * p_new

    denom_f = max(abs(f_fine), 1e-12)
    denom_m = max(abs(f_medium), 1e-12)
    e21_a = abs(eps21) / denom_f
    e32_a = abs(eps32) / denom_m
    r21_p = max(r21**p - 1.0, 1e-12)
    r32_p = max(r32**p - 1.0, 1e-12)
    gci_fine = 100.0 * safety_factor * e21_a / r21_p
    gci_med = 100.0 * safety_factor * e32_a / r32_p
    f_ext = (r21**p * f_fine - f_medium) / r21_p
    asymp = gci_med / max((r21**p) * gci_fine, 1e-12)
    return {
        "p_obs": float(p),
        "f_extrapolated": float(f_ext),
        "gci_fine_pct": float(gci_fine),
        "gci_medium_pct": float(gci_med),
        "asymptotic_ratio": float(asymp),
    }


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
    closure_relax: float = 0.25,
    include_variable_nu_curl: bool = True,
    source_override: np.ndarray | torch.Tensor | None = None,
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
        tol: Relative discrete steady-state PDE residual tolerance.
        cfl: Stability safety factor in (0, 0.9].
        wall_relax: Under-relaxation factor for no-slip wall vorticity BC.
        device: Torch compute device. Note: Apple Silicon ``mps`` does not support ``float64``;
            when ``device.type == "mps"``, this solver automatically falls back to CPU in
            ``float64`` to preserve ``< 1e-13`` spectral DST-I precision.
        closure_fn: Optional callable ``(v_vel, w_vel) -> (b_perp_grid, nu_t_grid)`` for
            two-way iterative a posteriori coupling where the closure is re-evaluated as
            secondary velocities (V, W) evolve.
        closure_update_every: Iteration cadence for invoking ``closure_fn``.
        closure_relax: Under-relaxation factor in ``(0, 1]`` applied to ``closure_fn``
            updates of ``(b_perp, nu_eff)`` to damp two-way coupling oscillations.
        include_variable_nu_curl: When ``True`` (default), uses the exact vector-calculus
            identity ``curl(div(2 nu_eff S))_x`` so solutions are invariant to the
            implicit/explicit splitting ``b = b_imp + b_exp``.
        source_override: Optional manufactured vorticity source (ny, nz) for MMS verification.
        check_every: Iteration cadence for host-side convergence checks (reduces GPU syncs).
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
    y_u = torch.arange(ny, device=dev, dtype=dtype) * float(dy)
    z_u = torch.arange(nz, device=dev, dtype=dtype) * float(dz)
    c_relax = float(min(max(closure_relax, 0.01), 1.0))

    if nu_t_grid is not None:
        nu_eff = float(nu) + torch.as_tensor(nu_t_grid, device=dev, dtype=dtype).clamp_min(0.0)
    else:
        nu_eff = torch.full((ny, nz), float(nu), device=dev, dtype=dtype)

    if source_override is not None:
        source = torch.as_tensor(source_override, device=dev, dtype=dtype).clone()
    else:
        source = compute_vorticity_source_torch(b_t, k_t, dy=dy, dz=dz)

    def _refresh_nu_operators(
        nu_field: torch.Tensor,
    ) -> tuple[bool, tuple[torch.Tensor, ...] | None, tuple[torch.Tensor, ...], torch.Tensor]:
        has_var = include_variable_nu_curl and float((nu_field.max() - nu_field.min()).item()) > 1e-14
        faces = _face_viscosities(nu_field)
        dt_d = (min(dy, dz) ** 2) / (4.0 * nu_field.max().clamp_min(1e-12))
        if not has_var:
            return False, None, faces, dt_d
        nu_y = _diff1_nonuniform_axis0(nu_field, y_u)[1:-1, 1:-1]
        nu_z = _diff1_nonuniform_axis1(nu_field, z_u)[1:-1, 1:-1]
        nu_yy = _diff2_nonuniform_axis0_int(nu_field, y_u)[:, 1:-1]
        nu_zz = _diff2_nonuniform_axis0_int(nu_field.T, z_u).T[1:-1, :]
        nu_yz = _diff1_nonuniform_axis1(_diff1_nonuniform_axis0(nu_field, y_u), z_u)[1:-1, 1:-1]
        grad_nu_max = (nu_y.abs() + nu_z.abs()).max().clamp_min(1e-12)
        dt_g = 0.5 * min(dy, dz) / grad_nu_max
        return True, (nu_y, nu_z, nu_yy, nu_zz, nu_yz), faces, torch.minimum(dt_d, dt_g)

    has_var_nu, nu_derivs, (nu_yp, nu_ym, nu_zp, nu_zm), dt_diff_t = _refresh_nu_operators(nu_eff)

    omega = torch.zeros((ny, nz), device=dev, dtype=dtype)
    psi = torch.zeros((ny, nz), device=dev, dtype=dtype)
    v_vel = torch.zeros((ny, nz), device=dev, dtype=dtype)
    w_vel = torch.zeros((ny, nz), device=dev, dtype=dtype)

    d_min = min(dy, dz)

    # Zero-source short circuit (e.g., pure linear Boussinesq with b_perp == 0 -> exact V=W=0)
    if closure_fn is None and float(source[1:-1, 1:-1].abs().max().item()) < 1e-15:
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
            diverged=False,
            termination_reason="zero_source",
        )

    converged = False
    diverged = False
    term_reason = "max_iter"
    rel_residual = float("inf")
    it = 0
    closure_updates = 0
    src_norm = float(torch.linalg.norm(source[1:-1, 1:-1]).item())
    check_cadence = max(int(check_every), 1)

    for it in range(1, max_iter + 1):
        if closure_fn is not None and it > 1 and (it - 1) % max(closure_update_every, 1) == 0:
            b_new, nu_t_new = closure_fn(v_vel, w_vel)
            b_t = (1.0 - c_relax) * b_t + c_relax * b_new.to(device=dev, dtype=dtype)
            source = compute_vorticity_source_torch(b_t, k_t, dy=dy, dz=dz)
            src_norm = float(torch.linalg.norm(source[1:-1, 1:-1]).item())
            if nu_t_new is not None:
                nu_target = float(nu) + nu_t_new.to(device=dev, dtype=dtype).clamp_min(0.0)
                nu_eff = (1.0 - c_relax) * nu_eff + c_relax * nu_target
                has_var_nu, nu_derivs, (nu_yp, nu_ym, nu_zp, nu_zm), dt_diff_t = (
                    _refresh_nu_operators(nu_eff)
                )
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

        if has_var_nu:
            diff_term = exact_variable_viscosity_curl_2d(
                nu_eff, omega, v_vel, w_vel, y_u, z_u, nu_derivs=nu_derivs
            )
        else:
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
        omega[1:-1, 1:-1] = omega[1:-1, 1:-1] + dt * rhs

        # Exact spectral Poisson solve: nabla^2 Psi = -Omega with Psi = 0 on walls
        psi = solve_poisson_dirichlet_2d(-omega[1:-1, 1:-1], dy=dy, dz=dz)

        # Under-relaxed Thom's no-slip wall vorticity boundary condition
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
            if not (math.isfinite(rhs_norm) and math.isfinite(wall_err_v)):
                diverged = True
                term_reason = "diverged_nonfinite"
                rel_residual = float("nan")
                break
            wall_rel = wall_err_v / wall_scale_v
            rel_residual = rhs_norm / max(src_norm, 1e-12)
            if src_norm < 1e-15 and rhs_norm < 1e-15:
                rel_residual = 0.0
                converged = True
                term_reason = "converged"
                break
            if rel_residual < tol and wall_rel < max(tol * 10.0, 1e-4) and it >= 25:
                converged = True
                term_reason = "converged"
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
        diverged=diverged,
        termination_reason=term_reason,
    )


def _diff1_nonuniform_axis0(f: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """2nd-order Lagrange first derivative along axis 0 on any strictly increasing 1D grid."""
    out = torch.empty_like(f)
    hp = (y[2:] - y[1:-1])[:, None]
    hm = (y[1:-1] - y[:-2])[:, None]
    out[1:-1] = (
        (hm / (hp * (hp + hm))) * f[2:]
        + ((hp - hm) / (hp * hm)) * f[1:-1]
        - (hp / (hm * (hp + hm))) * f[:-2]
    )
    h0, h1 = y[1] - y[0], y[2] - y[1]
    out[0] = (
        (-(2.0 * h0 + h1) / (h0 * (h0 + h1))) * f[0]
        + ((h0 + h1) / (h0 * h1)) * f[1]
        - (h0 / (h1 * (h0 + h1))) * f[2]
    )
    hn1, hn2 = y[-1] - y[-2], y[-2] - y[-3]
    out[-1] = (
        ((2.0 * hn1 + hn2) / (hn1 * (hn1 + hn2))) * f[-1]
        - ((hn1 + hn2) / (hn1 * hn2)) * f[-2]
        + (hn1 / (hn2 * (hn1 + hn2))) * f[-3]
    )
    return out


def _diff1_nonuniform_axis1(f: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """2nd-order Lagrange first derivative along axis 1 on any strictly increasing 1D grid."""
    return _diff1_nonuniform_axis0(f.T, z).T


def _diff2_nonuniform_axis0_int(f: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Conservative finite-volume 2nd derivative on interior nodes along axis 0."""
    hp = (y[2:] - y[1:-1])[:, None]
    hm = (y[1:-1] - y[:-2])[:, None]
    dy_c = 0.5 * (hp + hm)
    return ((f[2:] - f[1:-1]) / hp - (f[1:-1] - f[:-2]) / hm) / dy_c


def _fv_div_nu_grad_stretched(
    nu: torch.Tensor, f: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Conservative 5-point finite-volume ``div(nu grad f)`` on interior stretched-grid nodes."""
    hp_y = (y[2:] - y[1:-1])[:, None]
    hm_y = (y[1:-1] - y[:-2])[:, None]
    dy_c = 0.5 * (hp_y + hm_y)
    hp_z = (z[2:] - z[1:-1])[None, :]
    hm_z = (z[1:-1] - z[:-2])[None, :]
    dz_c = 0.5 * (hp_z + hm_z)

    nu_yp = 0.5 * (nu[2:, 1:-1] + nu[1:-1, 1:-1])
    nu_ym = 0.5 * (nu[:-2, 1:-1] + nu[1:-1, 1:-1])
    nu_zp = 0.5 * (nu[1:-1, 2:] + nu[1:-1, 1:-1])
    nu_zm = 0.5 * (nu[1:-1, :-2] + nu[1:-1, 1:-1])

    flux_y = (
        nu_yp * (f[2:, 1:-1] - f[1:-1, 1:-1]) / hp_y
        - nu_ym * (f[1:-1, 1:-1] - f[:-2, 1:-1]) / hm_y
    ) / dy_c
    flux_z = (
        nu_zp * (f[1:-1, 2:] - f[1:-1, 1:-1]) / hp_z
        - nu_zm * (f[1:-1, 1:-1] - f[1:-1, :-2]) / hm_z
    ) / dz_c
    return flux_y + flux_z


def exact_variable_viscosity_curl_2d(
    nu_eff: torch.Tensor,
    omega: torch.Tensor,
    v_vel: torch.Tensor,
    w_vel: torch.Tensor,
    y_coords: torch.Tensor,
    z_coords: torch.Tensor,
    nu_derivs: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Exact curl of ``div(2 nu_eff S)`` on interior nodes for spatially varying ``nu_eff``.

    Exact vector calculus identity for incompressible 2D flow (``dV/dy + dW/dz = 0``):
        ``curl(div(2 nu_eff S))_x = div(nu_eff grad Omega_x) + grad(nu_eff) . grad(Omega_x)``
        ``+ (d^2 nu_eff/dy^2 - d^2 nu_eff/dz^2)(dV/dz + dW/dy)``
        ``+ 2 (d^2 nu_eff/dydz)(dW/dz - dV/dy)``.
    """
    diff_int = _fv_div_nu_grad_stretched(nu_eff, omega, y_coords, z_coords)
    if nu_derivs is None:
        nu_y = _diff1_nonuniform_axis0(nu_eff, y_coords)[1:-1, 1:-1]
        nu_z = _diff1_nonuniform_axis1(nu_eff, z_coords)[1:-1, 1:-1]
        nu_yy = _diff2_nonuniform_axis0_int(nu_eff, y_coords)[:, 1:-1]
        nu_zz = _diff2_nonuniform_axis0_int(nu_eff.T, z_coords).T[1:-1, :]
        nu_yz = _diff1_nonuniform_axis1(_diff1_nonuniform_axis0(nu_eff, y_coords), z_coords)[
            1:-1, 1:-1
        ]
    else:
        nu_y, nu_z, nu_yy, nu_zz, nu_yz = nu_derivs

    om_y = _diff1_nonuniform_axis0(omega, y_coords)[1:-1, 1:-1]
    om_z = _diff1_nonuniform_axis1(omega, z_coords)[1:-1, 1:-1]
    dv_dy = _diff1_nonuniform_axis0(v_vel, y_coords)[1:-1, 1:-1]
    dv_dz = _diff1_nonuniform_axis1(v_vel, z_coords)[1:-1, 1:-1]
    dw_dy = _diff1_nonuniform_axis0(w_vel, y_coords)[1:-1, 1:-1]
    dw_dz = _diff1_nonuniform_axis1(w_vel, z_coords)[1:-1, 1:-1]

    return (
        diff_int
        + (nu_y * om_y + nu_z * om_z)
        + (nu_yy - nu_zz) * (dv_dz + dw_dy)
        + 2.0 * nu_yz * (dw_dz - dv_dy)
    )


def compute_vorticity_source_stretched(
    b_grid: torch.Tensor,
    k_grid: torch.Tensor,
    y_coords: torch.Tensor,
    z_coords: torch.Tensor,
) -> torch.Tensor:
    """Compute exact 2nd-order non-uniform curl of ``-div(2 k b)`` on stretched cross-sections."""
    t22 = 2.0 * k_grid * b_grid[:, :, 1, 1]
    t33 = 2.0 * k_grid * b_grid[:, :, 2, 2]
    t23 = 2.0 * k_grid * b_grid[:, :, 1, 2]
    fy = -(_diff1_nonuniform_axis0(t22, y_coords) + _diff1_nonuniform_axis1(t23, z_coords))
    fz = -(_diff1_nonuniform_axis0(t23, y_coords) + _diff1_nonuniform_axis1(t33, z_coords))
    return _diff1_nonuniform_axis0(fz, y_coords) - _diff1_nonuniform_axis1(fy, z_coords)


def _build_1d_fv_laplacian_eig(
    coords_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetrized finite-volume 1D Dirichlet Laplacian eigendecomposition on a stretched grid."""
    hp = coords_1d[2:] - coords_1d[1:-1]
    hm = coords_1d[1:-1] - coords_1d[:-2]
    dx = 0.5 * (hp + hm)
    n = dx.shape[0]
    diag = -(1.0 / hp + 1.0 / hm) / dx
    l_tilde = torch.diag(diag)
    if n > 1:
        off = 1.0 / (hp[:-1] * torch.sqrt(dx[:-1] * dx[1:]))
        idx = torch.arange(n - 1, device=coords_1d.device)
        l_tilde[idx, idx + 1] = off
        l_tilde[idx + 1, idx] = off
    evals, evecs = torch.linalg.eigh(l_tilde)
    return dx, evals, evecs


def solve_poisson_stretched_2d(
    rhs_interior: torch.Tensor,
    y_coords: torch.Tensor,
    z_coords: torch.Tensor,
) -> torch.Tensor:
    """Solve ``nabla^2 psi = rhs`` with ``psi|_wall = 0`` exactly on any separable stretched mesh."""
    dy_c, lam_y, q_y = _build_1d_fv_laplacian_eig(y_coords)
    dz_c, lam_z, q_z = _build_1d_fv_laplacian_eig(z_coords)
    sq_dy = torch.sqrt(dy_c)[:, None]
    sq_dz = torch.sqrt(dz_c)[None, :]
    denom = lam_y[:, None] + lam_z[None, :]
    rhs_t = sq_dy * rhs_interior * sq_dz
    spec = q_y.T @ rhs_t @ q_z
    return (q_y @ (spec / denom) @ q_z.T) / (sq_dy * sq_dz)


def _upwind_advection_stretched(
    v_vel: torch.Tensor,
    w_vel: torch.Tensor,
    omega: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    hp_y = (y[2:] - y[1:-1])[:, None]
    hm_y = (y[1:-1] - y[:-2])[:, None]
    hp_z = (z[2:] - z[1:-1])[None, :]
    hm_z = (z[1:-1] - z[:-2])[None, :]
    vi = v_vel[1:-1, 1:-1]
    wi = w_vel[1:-1, 1:-1]
    dom_dy = torch.where(
        vi >= 0.0,
        (omega[1:-1, 1:-1] - omega[:-2, 1:-1]) / hm_y,
        (omega[2:, 1:-1] - omega[1:-1, 1:-1]) / hp_y,
    )
    dom_dz = torch.where(
        wi >= 0.0,
        (omega[1:-1, 1:-1] - omega[1:-1, :-2]) / hm_z,
        (omega[1:-1, 2:] - omega[1:-1, 1:-1]) / hp_z,
    )
    return vi * dom_dy + wi * dom_dz


def _advection_stretched(
    v_vel: torch.Tensor,
    w_vel: torch.Tensor,
    omega: torch.Tensor,
    nu_eff: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    scheme: str = "hybrid",
) -> torch.Tensor:
    """Compute advection ``V dOmega/dy + W dOmega/dz`` on a stretched mesh.

    ``scheme="hybrid"`` uses 2nd-order non-uniform Lagrange central differences wherever
    local cell Peclet number ``Pe <= 1.5`` and smoothly blends to 1st-order upwind for
    ``Pe >= 2.5`` — combining 2nd-order spatial accuracy with oscillation-free stability.
    """
    upw = _upwind_advection_stretched(v_vel, w_vel, omega, y, z)
    if scheme == "upwind":
        return upw
    vi = v_vel[1:-1, 1:-1]
    wi = w_vel[1:-1, 1:-1]
    dom_dy_c = _diff1_nonuniform_axis0(omega, y)[1:-1, 1:-1]
    dom_dz_c = _diff1_nonuniform_axis1(omega, z)[1:-1, 1:-1]
    cen = vi * dom_dy_c + wi * dom_dz_c
    if scheme == "central":
        return cen
    dy_c = (0.5 * (y[2:] - y[:-2]))[:, None]
    dz_c = (0.5 * (z[2:] - z[:-2]))[None, :]
    nu_i = nu_eff[1:-1, 1:-1].clamp_min(1e-12)
    pe = torch.maximum(vi.abs() * dy_c, wi.abs() * dz_c) / (2.0 * nu_i)
    blend_upw = torch.clamp((pe - 1.5) / 1.0, 0.0, 1.0)
    return (1.0 - blend_upw) * cen + blend_upw * upw


def solve_duct_secondary_flow_stretched(
    b_grid: np.ndarray | torch.Tensor,
    k_grid: np.ndarray | torch.Tensor,
    y_coords: np.ndarray | torch.Tensor,
    z_coords: np.ndarray | torch.Tensor,
    nu: float,
    nu_t_grid: np.ndarray | torch.Tensor | None = None,
    max_iter: int = 4000,
    tol: float = 1e-5,
    wall_relax: float = 0.12,
    include_variable_nu_curl: bool = True,
    advection_scheme: str = "hybrid",
    wall_bc: str = "woods",
    cfl_adv: float = 0.45,
    source_override: np.ndarray | torch.Tensor | None = None,
    device: torch.device | None = None,
    check_every: int = 50,
) -> SecondaryFlowSolution:
    """Solve 2D square-duct secondary flow on uniform or wall-stretched meshes in ``float64``.

    Uses exact separable finite-volume eigendecomposition for both the Poisson equation
    and spectral preconditioning ``(I - dtau * nu_max * L_stretched)^(-1)``, combined with:
      - dynamic advective CFL + variable-viscosity gradient step limits,
      - Peclet-blended 2nd-order central / 1st-order upwind advection (``advection_scheme``),
      - 2nd-order Woods (default) or 1st-order Thom no-slip wall vorticity BC (``wall_bc``),
      - automatic non-finite / residual-spike rollback with adaptive ``dtau`` & ``wall_relax``
        backoff so fine high-aspect stretched grids (e.g. ``n=129``, 8:1+ stretch) converge
        without ``NaN`` divergence.
    """
    dev = device if device is not None else torch.device("cpu")
    if dev.type == "mps":
        dev = torch.device("cpu")
    dtype = torch.float64

    b_t = torch.as_tensor(b_grid, device=dev, dtype=dtype)
    k_t = torch.as_tensor(k_grid, device=dev, dtype=dtype)
    y_t = torch.as_tensor(y_coords, device=dev, dtype=dtype).ravel()
    z_t = torch.as_tensor(z_coords, device=dev, dtype=dtype).ravel()
    ny, nz = k_t.shape
    if y_t.shape[0] != ny or z_t.shape[0] != nz:
        raise ValueError(
            f"Stretched grid coordinates ({y_t.shape[0]}, {z_t.shape[0]}) do not match k_grid {(ny, nz)}"
        )

    if nu_t_grid is not None:
        nu_eff = float(nu) + torch.as_tensor(nu_t_grid, device=dev, dtype=dtype).clamp_min(0.0)
        has_var_nu = include_variable_nu_curl and float((nu_eff.max() - nu_eff.min()).item()) > 1e-14
    else:
        nu_eff = torch.full((ny, nz), float(nu), device=dev, dtype=dtype)
        has_var_nu = False

    if source_override is not None:
        source = torch.as_tensor(source_override, device=dev, dtype=dtype).clone()
    else:
        source = compute_vorticity_source_stretched(b_t, k_t, y_t, z_t)
    src_int = source[1:-1, 1:-1]
    src_norm = float(torch.linalg.norm(src_int).item())

    omega = torch.zeros((ny, nz), device=dev, dtype=dtype)
    psi = torch.zeros((ny, nz), device=dev, dtype=dtype)
    v_vel = torch.zeros((ny, nz), device=dev, dtype=dtype)
    w_vel = torch.zeros((ny, nz), device=dev, dtype=dtype)

    if src_norm < 1e-15:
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
            diverged=False,
            termination_reason="zero_source",
        )

    dy_c, lam_y, q_y = _build_1d_fv_laplacian_eig(y_t)
    dz_c, lam_z, q_z = _build_1d_fv_laplacian_eig(z_t)
    sq_dy = torch.sqrt(dy_c)[:, None]
    sq_dz = torch.sqrt(dz_c)[None, :]
    denom_lap = lam_y[:, None] + lam_z[None, :]
    dy_c_2d = dy_c[:, None]
    dz_c_2d = dz_c[None, :]

    nu_derivs: tuple[torch.Tensor, ...] | None = None
    dt_var_nu = float("inf")
    if has_var_nu:
        nu_y = _diff1_nonuniform_axis0(nu_eff, y_t)[1:-1, 1:-1]
        nu_z = _diff1_nonuniform_axis1(nu_eff, z_t)[1:-1, 1:-1]
        nu_yy = _diff2_nonuniform_axis0_int(nu_eff, y_t)[:, 1:-1]
        nu_zz = _diff2_nonuniform_axis0_int(nu_eff.T, z_t).T[1:-1, :]
        nu_yz = _diff1_nonuniform_axis1(_diff1_nonuniform_axis0(nu_eff, y_t), z_t)[1:-1, 1:-1]
        nu_derivs = (nu_y, nu_z, nu_yy, nu_zz, nu_yz)
        grad_rate = float(
            (nu_y.abs() / dy_c_2d + nu_z.abs() / dz_c_2d).max().clamp_min(1e-12).item()
        )
        dt_var_nu = 0.4 / grad_rate

    nu_max = max(float(nu_eff.max().item()), 1e-12)
    h_y0 = float((y_t[1] - y_t[0]).item())
    h_y1 = float((y_t[-1] - y_t[-2]).item())
    h_z0 = float((z_t[1] - z_t[0]).item())
    h_z1 = float((z_t[-1] - z_t[-2]).item())
    h_wall_min = min(h_y0, h_y1, h_z0, h_z1)
    domain_l = max(float((y_t[-1] - y_t[0]).item()), float((z_t[-1] - z_t[0]).item()))

    # Base pseudo-time step capped by domain diffusion, variable-nu gradients, and wall stiffness
    dt_base = min(0.05 * (domain_l**2) / nu_max, 0.08, dt_var_nu)
    # Limit wall-coupling amplification on fine stretched boundaries (e.g. n=129, 8:1+ stretch)
    wall_stiff = nu_max * dt_base / max(h_wall_min * h_wall_min, 1e-12)
    wall_relax_eff = min(float(wall_relax), 0.12 / max(1.0, math.sqrt(wall_stiff / 20.0)))
    if wall_bc == "woods":
        wall_relax_eff = min(wall_relax_eff, 0.08)

    dtau_scale = 1.0
    dtau_cur = dt_base
    prec = 1.0 - dtau_cur * nu_max * denom_lap

    converged = False
    diverged = False
    term_reason = "max_iter"
    rel_residual = 1.0
    best_residual = float("inf")
    backoffs = 0
    max_backoffs = 8
    last_good: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    it = 0

    for it in range(1, max_iter + 1):
        # Dynamic advective CFL step cap: dtau <= cfl_adv / max(|V|/dy + |W|/dz)
        adv_rate = float(
            (v_vel[1:-1, 1:-1].abs() / dy_c_2d + w_vel[1:-1, 1:-1].abs() / dz_c_2d).max().item()
        )
        dt_adv = (cfl_adv / adv_rate) if adv_rate > 1e-12 else dt_base
        dtau_target = dtau_scale * min(dt_base, dt_adv)
        if abs(dtau_target - dtau_cur) / max(dtau_cur, 1e-12) > 0.05:
            dtau_cur = dtau_target
            prec = 1.0 - dtau_cur * nu_max * denom_lap

        if has_var_nu:
            diff_int = exact_variable_viscosity_curl_2d(
                nu_eff, omega, v_vel, w_vel, y_t, z_t, nu_derivs=nu_derivs
            )
        else:
            diff_int = _fv_div_nu_grad_stretched(nu_eff, omega, y_t, z_t)
        adv_int = _advection_stretched(
            v_vel, w_vel, omega, nu_eff, y_t, z_t, scheme=advection_scheme
        )
        res_int = diff_int - adv_int + src_int

        r_t = sq_dy * (dtau_cur * res_int) * sq_dz
        d_om = (q_y @ ((q_y.T @ r_t @ q_z) / prec) @ q_z.T) / (sq_dy * sq_dz)
        omega[1:-1, 1:-1] = omega[1:-1, 1:-1] + d_om

        rhs_p = sq_dy * (-omega[1:-1, 1:-1]) * sq_dz
        psi[1:-1, 1:-1] = (q_y @ ((q_y.T @ rhs_p @ q_z) / denom_lap) @ q_z.T) / (sq_dy * sq_dz)
        psi[0, :] = 0.0
        psi[-1, :] = 0.0
        psi[:, 0] = 0.0
        psi[:, -1] = 0.0

        # No-slip wall vorticity boundary condition: 2nd-order Woods or 1st-order Thom
        if wall_bc == "woods":
            om_b0 = -3.0 * psi[1, 1:-1] / (h_y0 * h_y0) - 0.5 * omega[1, 1:-1]
            om_b1 = -3.0 * psi[-2, 1:-1] / (h_y1 * h_y1) - 0.5 * omega[-2, 1:-1]
            om_l0 = -3.0 * psi[1:-1, 1] / (h_z0 * h_z0) - 0.5 * omega[1:-1, 1]
            om_l1 = -3.0 * psi[1:-1, -2] / (h_z1 * h_z1) - 0.5 * omega[1:-1, -2]
        else:
            om_b0 = -2.0 * psi[1, 1:-1] / (h_y0 * h_y0)
            om_b1 = -2.0 * psi[-2, 1:-1] / (h_y1 * h_y1)
            om_l0 = -2.0 * psi[1:-1, 1] / (h_z0 * h_z0)
            om_l1 = -2.0 * psi[1:-1, -2] / (h_z1 * h_z1)

        omega[0, 1:-1] = (1.0 - wall_relax_eff) * omega[0, 1:-1] + wall_relax_eff * om_b0
        omega[-1, 1:-1] = (1.0 - wall_relax_eff) * omega[-1, 1:-1] + wall_relax_eff * om_b1
        omega[1:-1, 0] = (1.0 - wall_relax_eff) * omega[1:-1, 0] + wall_relax_eff * om_l0
        omega[1:-1, -1] = (1.0 - wall_relax_eff) * omega[1:-1, -1] + wall_relax_eff * om_l1
        omega[0, 0] = omega[0, -1] = omega[-1, 0] = omega[-1, -1] = 0.0

        v_vel = _diff1_nonuniform_axis1(psi, z_t)
        w_vel = -_diff1_nonuniform_axis0(psi, y_t)
        v_vel[0, :] = v_vel[-1, :] = v_vel[:, 0] = v_vel[:, -1] = 0.0
        w_vel[0, :] = w_vel[-1, :] = w_vel[:, 0] = w_vel[:, -1] = 0.0

        if it % check_every == 0 or it == max_iter:
            wall_err = torch.max(
                torch.stack(
                    [
                        (omega[0, 1:-1] - om_b0).abs().max(),
                        (omega[-1, 1:-1] - om_b1).abs().max(),
                        (omega[1:-1, 0] - om_l0).abs().max(),
                        (omega[1:-1, -1] - om_l1).abs().max(),
                    ]
                )
            )
            wall_scale = omega.abs().max().clamp_min(1e-12)
            rhs_norm_v, wall_err_v, wall_scale_v = torch.stack(
                [torch.linalg.norm(res_int), wall_err, wall_scale]
            ).tolist()
            rel_residual = rhs_norm_v / max(src_norm, 1e-12)
            wall_rel = wall_err_v / wall_scale_v

            is_bad = (not math.isfinite(rel_residual)) or (not math.isfinite(wall_rel))
            is_spike = (it > check_every) and (best_residual < float("inf")) and (
                rel_residual > 5.0 * max(best_residual, 1e-2)
            )
            if is_bad or is_spike:
                if backoffs < max_backoffs:
                    backoffs += 1
                    dtau_scale *= 0.5
                    wall_relax_eff *= 0.5
                    dtau_cur = dtau_scale * min(dt_base, dt_adv)
                    prec = 1.0 - dtau_cur * nu_max * denom_lap
                    if last_good is not None:
                        omega, psi, v_vel, w_vel = (t.clone() for t in last_good)
                    else:
                        omega.zero_()
                        psi.zero_()
                        v_vel.zero_()
                        w_vel.zero_()
                    continue
                diverged = True
                term_reason = "diverged_nonfinite" if is_bad else "diverged_residual_growth"
                break

            if rel_residual < best_residual:
                best_residual = rel_residual
                last_good = (omega.clone(), psi.clone(), v_vel.clone(), w_vel.clone())

            if rel_residual < tol and wall_rel < max(tol * 20.0, 2e-4) and it >= 25:
                converged = True
                term_reason = "converged"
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
        coupled_closure_updates=0,
        diverged=diverged,
        termination_reason=term_reason,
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
    y_coords: np.ndarray | None = None,
    z_coords: np.ndarray | None = None,
    k_ref_grid: np.ndarray | None = None,
    dns_v_grid: np.ndarray | None = None,
    dns_w_grid: np.ndarray | None = None,
    use_exact_variable_nu_curl: bool = True,
) -> tuple[dict[str, Any], dict[str, SecondaryFlowSolution]]:
    """Run secondary-flow RANS evaluation for Ref, Boussinesq, and TBNN on uniform or stretched grids.

    Supports:
      - Uniform grids via exact DST-I Poisson (optional two-way ``closure_fn`` coupling).
      - Wall-stretched DNS grids (``y_coords``, ``z_coords`` provided) via exact separable
        finite-volume eigendecomposition + exact variable-``nu_eff`` viscous curl, consistent
        DNS ``k_ref_grid`` stress scaling, and direct validation against real DNS velocities
        ``(dns_v_grid, dns_w_grid)``.
    """
    k_ref_eff = k_ref_grid if k_ref_grid is not None else k_grid
    nu_t_bous = c_mu * (np.maximum(k_grid, 1e-12) ** 2) / np.maximum(eps_grid, 1e-12)
    use_stretched = y_coords is not None and z_coords is not None

    if use_stretched:
        assert y_coords is not None and z_coords is not None
        # On real stretched DNS grids, solve exact molecular-nu momentum curl for DNS reference
        # (full b_ref * k_ref, zero eddy-viscosity approximation) and Wu split for TBNN!
        if b_nonlinear_ref_grid is not None and nu_t_ref_grid is not None:
            sol_ref = solve_duct_secondary_flow_stretched(
                b_nonlinear_ref_grid,
                k_ref_eff,
                y_coords=y_coords,
                z_coords=z_coords,
                nu=nu,
                nu_t_grid=nu_t_ref_grid,
                max_iter=max_iter,
                include_variable_nu_curl=use_exact_variable_nu_curl,
                device=device,
            )
        else:
            sol_ref = solve_duct_secondary_flow_stretched(
                b_ref_grid,
                k_ref_eff,
                y_coords=y_coords,
                z_coords=z_coords,
                nu=nu,
                nu_t_grid=None,
                max_iter=max_iter,
                include_variable_nu_curl=False,
                device=device,
            )
        if b_nonlinear_pred_grid is not None:
            b_perp_tbnn = b_nonlinear_pred_grid
            nu_t_tbnn: np.ndarray | None = nu_t_pred_grid
        else:
            b_perp_tbnn = b_pred_grid
            nu_t_tbnn = None
        sol_tbnn_oneway = solve_duct_secondary_flow_stretched(
            b_perp_tbnn,
            k_grid,
            y_coords=y_coords,
            z_coords=z_coords,
            nu=nu,
            nu_t_grid=nu_t_tbnn,
            max_iter=max_iter,
            include_variable_nu_curl=use_exact_variable_nu_curl,
            device=device,
        )
        sol_tbnn = sol_tbnn_oneway
        sol_bous = solve_duct_secondary_flow_stretched(
            np.zeros_like(b_boussinesq_grid),
            k_grid,
            y_coords=y_coords,
            z_coords=z_coords,
            nu=nu,
            nu_t_grid=nu_t_bous,
            max_iter=max_iter,
            include_variable_nu_curl=use_exact_variable_nu_curl,
            device=device,
        )
        coupling_mode = "stretched_exact_var_nu_curl"
    else:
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
            b_perp_ref, k_ref_eff, dy=dy, dz=dz, nu=nu, nu_t_grid=nu_t_ref, max_iter=max_iter, device=device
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
        coupling_mode = "two_way_coupled" if closure_fn is not None else "wu2018_implicit_explicit"

    speed_ref = np.hypot(sol_ref.v_mean, sol_ref.w_mean)
    speed_tbnn = np.hypot(sol_tbnn.v_mean, sol_tbnn.w_mean)
    speed_tbnn_oneway = np.hypot(sol_tbnn_oneway.v_mean, sol_tbnn_oneway.w_mean)
    speed_bous = np.hypot(sol_bous.v_mean, sol_bous.w_mean)

    def _rel_l2(pred: np.ndarray, ref: np.ndarray) -> float:
        denom = float(np.linalg.norm(ref))
        return float(np.linalg.norm(pred - ref) / max(denom, 1e-12))

    def _vw_corr(vp: np.ndarray, wp: np.ndarray, vr: np.ndarray, wr: np.ndarray) -> float:
        a = np.concatenate([vp.ravel(), wp.ravel()])
        b = np.concatenate([vr.ravel(), wr.ravel()])
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    canonical_regime = (
        "semi-coupled" if (closure_fn is not None and not use_stretched) else "frozen-RANS"
    )
    metrics: dict[str, Any] = {
        "coupling_mode": coupling_mode,
        "coupling_regime": canonical_regime,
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
    if dns_v_grid is not None and dns_w_grid is not None:
        speed_dns = np.hypot(dns_v_grid, dns_w_grid)
        metrics["dns_u_ref_validation"] = {
            "peak_secondary_speed_dns": float(speed_dns.max()),
            "tbnn_vs_dns_speed_rel_l2": _rel_l2(speed_tbnn, speed_dns),
            "tbnn_vs_dns_v_rel_l2": _rel_l2(sol_tbnn.v_mean, dns_v_grid),
            "tbnn_vs_dns_w_rel_l2": _rel_l2(sol_tbnn.w_mean, dns_w_grid),
            "tbnn_vs_dns_vw_corr": _vw_corr(sol_tbnn.v_mean, sol_tbnn.w_mean, dns_v_grid, dns_w_grid),
            "ref_solver_vs_dns_speed_rel_l2": _rel_l2(speed_ref, speed_dns),
            "ref_solver_vs_dns_vw_corr": _vw_corr(
                sol_ref.v_mean, sol_ref.w_mean, dns_v_grid, dns_w_grid
            ),
            "boussinesq_vs_dns_speed_rel_l2": _rel_l2(speed_bous, speed_dns),
        }
    solutions = {
        "ref": sol_ref,
        "tbnn": sol_tbnn,
        "tbnn_oneway": sol_tbnn_oneway,
        "boussinesq": sol_bous,
    }
    return metrics, solutions
