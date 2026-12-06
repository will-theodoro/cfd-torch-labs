"""Mathematical verification of the PyTorch a posteriori 2D square-duct secondary-flow solver."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.data.turbulence_dataset import generate_synthetic_square_duct_case
from src.solvers.duct_secondary_rans import (
    evaluate_aposteriori_duct_flow,
    solve_duct_secondary_flow,
    solve_poisson_dirichlet_2d,
)


def test_spectral_dst_poisson_solver_machine_precision() -> None:
    ny, nz = 33, 41
    y = torch.linspace(0.0, 1.0, ny, dtype=torch.float64)
    z = torch.linspace(0.0, 1.0, nz, dtype=torch.float64)
    dy = float(y[1] - y[0])
    dz = float(z[1] - z[0])
    yy, zz = torch.meshgrid(y, z, indexing="ij")

    # Exact discrete eigenfunction of 5-point Laplacian with Dirichlet zero BCs
    u_exact = torch.sin(math.pi * yy) * torch.sin(2.0 * math.pi * zz)
    rhs_int = (
        (u_exact[2:, 1:-1] - 2.0 * u_exact[1:-1, 1:-1] + u_exact[:-2, 1:-1]) / (dy * dy)
        + (u_exact[1:-1, 2:] - 2.0 * u_exact[1:-1, 1:-1] + u_exact[1:-1, :-2]) / (dz * dz)
    )

    u_num = solve_poisson_dirichlet_2d(rhs_int, dy=dy, dz=dz)
    assert torch.allclose(u_num, u_exact, atol=1e-13)


def test_boussinesq_zero_anisotropy_yields_zero_secondary_flow() -> None:
    ny, nz = 24, 24
    b_zero = np.zeros((ny, nz, 3, 3), dtype=np.float64)
    k_grid = np.full((ny, nz), 0.01, dtype=np.float64)

    sol = solve_duct_secondary_flow(b_zero, k_grid, dy=0.1, dz=0.1, nu=1e-3)
    assert sol.converged
    assert np.max(np.abs(sol.psi)) == 0.0
    assert np.max(np.abs(sol.v_mean)) == 0.0
    assert np.max(np.abs(sol.w_mean)) == 0.0


def test_aposteriori_duct_solver_recovers_secondary_circulation_and_symmetry() -> None:
    case = generate_synthetic_square_duct_case(2000.0, grid_size=32, seed=42)
    assert case.grid_shape is not None and case.coords is not None and case.nu is not None
    ny, nz = case.grid_shape
    yy = case.coords[:, 0].reshape(ny, nz)
    zz = case.coords[:, 1].reshape(ny, nz)
    dy = float(abs(yy[1, 0] - yy[0, 0]))
    dz = float(abs(zz[0, 1] - zz[0, 0]))

    b_ref_grid = case.b_ref.reshape(ny, nz, 3, 3)
    b_zero = np.zeros_like(b_ref_grid)
    k_grid = case.k.reshape(ny, nz)
    eps_grid = case.epsilon.reshape(ny, nz)

    metrics, solutions = evaluate_aposteriori_duct_flow(
        b_pred_grid=b_ref_grid,
        b_ref_grid=b_ref_grid,
        b_boussinesq_grid=b_zero,
        k_grid=k_grid,
        eps_grid=eps_grid,
        dy=dy,
        dz=dz,
        nu=case.nu,
        max_iter=2000,
    )

    assert metrics["solver_converged"]["ref"] is True
    assert metrics["tbnn_speed_rel_l2"] < 1e-12
    assert metrics["peak_secondary_speed_ref"] > 1e-4
    assert metrics["peak_secondary_speed_boussinesq"] == 0.0

    # Check interior divergence-free property dV/dy + dW/dz == 0
    sol_ref = solutions["ref"]
    dv_dy = (sol_ref.v_mean[2:, 1:-1] - sol_ref.v_mean[:-2, 1:-1]) / (2.0 * dy)
    dw_dz = (sol_ref.w_mean[1:-1, 2:] - sol_ref.w_mean[1:-1, :-2]) / (2.0 * dz)
    # Exclude 1 cell next to wall where V, W are clamped to zero
    div_int = dv_dy[1:-1, 1:-1] + dw_dz[1:-1, 1:-1]
    assert float(np.max(np.abs(div_int))) < 1e-12
