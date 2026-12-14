"""Mathematical verification of the PyTorch a posteriori 2D square-duct secondary-flow solver."""

from __future__ import annotations

import math

import numpy as np
import torch

from src.data.turbulence_dataset import generate_synthetic_square_duct_case
from src.solvers.duct_secondary_rans import (
    _diff1_nonuniform_axis0,
    _diff1_nonuniform_axis1,
    compute_grid_convergence_index,
    evaluate_aposteriori_duct_flow,
    solve_duct_secondary_flow,
    solve_duct_secondary_flow_stretched,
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


def test_stretched_solver_full_mms_convergence_and_gci() -> None:
    """Full stretched-solver MMS (advection + Woods wall BC + Poisson) on ~7:1 tanh grids.

    Verifies zero NaN divergence up to n=129 (audit N1 regression) and true ~2nd-order
    spatial convergence with Roache Grid Convergence Index (GCI).
    """

    def _tanh_grid(n: int, beta: float = 1.65) -> torch.Tensor:
        xi = torch.linspace(-1.0, 1.0, n, dtype=torch.float64)
        return torch.tanh(beta * xi) / math.tanh(beta)

    nu = 0.01
    amp = 0.05
    psi_errs: list[float] = []
    psi_peaks: list[float] = []
    h_maxs: list[float] = []

    for n in (33, 65, 129):
        y = _tanh_grid(n)
        z = _tanh_grid(n)
        yy, zz = torch.meshgrid(y, z, indexing="ij")
        h_maxs.append(float((y[1:] - y[:-1]).max().item()))

        f = lambda x: (1.0 - x**2) ** 2  # noqa: E731
        df = lambda x: -4.0 * x * (1.0 - x**2)  # noqa: E731
        d2f = lambda x: 12.0 * x**2 - 4.0  # noqa: E731
        d3f = lambda x: 24.0 * x  # noqa: E731
        d4f = lambda x: torch.full_like(x, 24.0)  # noqa: E731

        psi_e = amp * f(yy) * f(zz)
        v_e = amp * f(yy) * df(zz)
        w_e = -amp * df(yy) * f(zz)
        dom_dy = -amp * (d3f(yy) * f(zz) + df(yy) * d2f(zz))
        dom_dz = -amp * (d2f(yy) * df(zz) + f(yy) * d3f(zz))
        lap_om = -amp * (d4f(yy) * f(zz) + 2.0 * d2f(yy) * d2f(zz) + f(yy) * d4f(zz))
        src_mms = v_e * dom_dy + w_e * dom_dz - nu * lap_om

        sol = solve_duct_secondary_flow_stretched(
            b_grid=np.zeros((n, n, 3, 3), dtype=np.float64),
            k_grid=np.ones((n, n), dtype=np.float64),
            y_coords=y,
            z_coords=z,
            nu=nu,
            nu_t_grid=None,
            max_iter=4000,
            tol=1e-6,
            source_override=src_mms,
        )
        assert sol.converged and not sol.diverged, f"n={n} failed: {sol.termination_reason}"
        psi_num = torch.tensor(sol.psi, dtype=torch.float64)
        psi_errs.append(float(torch.linalg.norm(psi_num - psi_e) / torch.linalg.norm(psi_e)))
        psi_peaks.append(float(np.abs(sol.psi).max()))

    p_fine = math.log(psi_errs[1] / psi_errs[2]) / math.log(h_maxs[1] / h_maxs[2])
    gci = compute_grid_convergence_index(
        psi_peaks[2],
        psi_peaks[1],
        psi_peaks[0],
        r21=h_maxs[1] / h_maxs[2],
        r32=h_maxs[0] / h_maxs[1],
    )
    assert psi_errs[2] < 1e-3
    assert p_fine > 1.85
    assert gci["gci_fine_pct"] < 0.25


def test_uniform_solver_implicit_explicit_split_invariance() -> None:
    """Audit N2: uniform solver with exact variable-nu curl is invariant to implicit/explicit split."""
    n = 25
    y = torch.linspace(-1.0, 1.0, n, dtype=torch.float64)
    z = y.clone()
    dy = float(y[1] - y[0])
    yy, zz = torch.meshgrid(y, z, indexing="ij")

    k_grid = torch.full((n, n), 0.05, dtype=torch.float64)
    b_tot = torch.zeros((n, n, 3, 3), dtype=torch.float64)
    mode = 0.05 * torch.sin(math.pi * yy) * torch.sin(math.pi * zz)
    b_tot[:, :, 1, 1] = mode
    b_tot[:, :, 2, 2] = -mode
    nu = 0.005

    sol0 = solve_duct_secondary_flow(
        b_tot, k_grid, dy=dy, dz=dy, nu=nu, nu_t_grid=None, max_iter=8000, tol=1e-6
    )
    assert sol0.converged
    v0 = torch.tensor(sol0.v_mean, dtype=torch.float64)
    w0 = torch.tensor(sol0.w_mean, dtype=torch.float64)
    s0 = torch.zeros((n, n, 3, 3), dtype=torch.float64)
    s0[:, :, 1, 1] = _diff1_nonuniform_axis0(v0, y)
    s0[:, :, 2, 2] = _diff1_nonuniform_axis1(w0, z)
    s0[:, :, 1, 2] = 0.5 * (
        _diff1_nonuniform_axis1(v0, z) + _diff1_nonuniform_axis0(w0, y)
    )
    s0[:, :, 2, 1] = s0[:, :, 1, 2]

    nu_t = (
        0.015
        * (1.0 - yy**2)
        * (1.0 - zz**2)
        * (1.0 + 0.5 * torch.sin(math.pi * yy) * torch.cos(math.pi * zz))
    )
    b_exp = b_tot + (nu_t / k_grid)[..., None, None] * s0

    sol_exact = solve_duct_secondary_flow(
        b_exp,
        k_grid,
        dy=dy,
        dz=dy,
        nu=nu,
        nu_t_grid=nu_t,
        max_iter=8000,
        tol=1e-6,
        include_variable_nu_curl=True,
    )
    sol_approx = solve_duct_secondary_flow(
        b_exp,
        k_grid,
        dy=dy,
        dz=dy,
        nu=nu,
        nu_t_grid=nu_t,
        max_iter=8000,
        tol=1e-6,
        include_variable_nu_curl=False,
    )
    assert sol_exact.converged and sol_approx.converged
    spd0 = np.hypot(sol0.v_mean, sol0.w_mean)
    err_exact = float(np.linalg.norm(np.hypot(sol_exact.v_mean, sol_exact.w_mean) - spd0) / np.linalg.norm(spd0))
    err_approx = float(np.linalg.norm(np.hypot(sol_approx.v_mean, sol_approx.w_mean) - spd0) / np.linalg.norm(spd0))
    assert err_exact < 0.02, f"Exact variable-nu curl split error too large: {err_exact:.3%}"
    assert err_exact < 0.1 * err_approx, "Exact variable-nu curl must dramatically beat approximate split"
