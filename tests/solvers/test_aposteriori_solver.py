"""Mathematical verification of the PyTorch a posteriori 2D square-duct secondary-flow solver."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from src.core.registry import MODEL_REGISTRY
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
from src.solvers.implicit_diff_rans import (
    CANONICAL_IMPLICIT_RANS_COUPLING,
    solve_differentiable_duct_rans,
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


def test_implicit_diff_rans_gradient_vs_finite_differences_17x17_float64() -> None:
    """Compare O(1)-VRAM implicit adjoint dL/dtheta against central finite differences on 17x17 float64."""
    n = 17
    y = torch.linspace(-1.0, 1.0, n, dtype=torch.float64)
    z = y.clone()
    dy = float(y[1] - y[0])
    dz = float(z[1] - z[0])
    yy, zz = torch.meshgrid(y, z, indexing="ij")

    k_grid = torch.full((n, n), 0.05, dtype=torch.float64)
    nu = 0.01

    # Smooth symmetric traceless basis fields for (b_22 - b_33) and b_23 plus variable eddy viscosity
    phi_norm_1 = torch.sin(math.pi * yy) * torch.sin(math.pi * zz)
    phi_norm_2 = torch.sin(2.0 * math.pi * yy) * torch.sin(math.pi * zz)
    phi_shear = (1.0 - yy**2) * (1.0 - zz**2) * yy * zz
    phi_nut = (1.0 - yy**2) * (1.0 - zz**2)

    def _build_fields(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b_grid = torch.zeros((n, n, 3, 3), dtype=torch.float64)
        b_diff = theta[0] * phi_norm_1 + theta[1] * phi_norm_2
        b_23 = theta[2] * phi_shear
        b_grid = b_grid.clone()
        b_grid[:, :, 1, 1] = b_diff
        b_grid[:, :, 2, 2] = -b_diff
        b_grid[:, :, 1, 2] = b_23
        b_grid[:, :, 2, 1] = b_23
        nu_t = theta[3] * phi_nut
        return b_grid, nu_t

    # Target velocities from a nearby ground-truth parameter vector
    theta_ref = torch.tensor([0.08, -0.025, 0.06, 0.012], dtype=torch.float64)
    with torch.no_grad():
        b_ref, nut_ref = _build_fields(theta_ref)
        ref_out = solve_differentiable_duct_rans(
            b_ref,
            k_grid,
            dy=dy,
            dz=dz,
            nu=nu,
            nu_t_grid=nut_ref,
            max_iter=6000,
            tol=1.0e-10,
        )
        v_target = ref_out["v_mean"].detach()
        w_target = ref_out["w_mean"].detach()

    theta0 = torch.tensor([0.05, 0.015, 0.03, 0.008], dtype=torch.float64, requires_grad=True)

    def _eval_loss(th: torch.Tensor) -> tuple[torch.Tensor, str]:
        b_g, nut_g = _build_fields(th)
        out = solve_differentiable_duct_rans(
            b_g,
            k_grid,
            dy=dy,
            dz=dz,
            nu=nu,
            nu_t_grid=nut_g,
            max_iter=6000,
            tol=1.0e-10,
            adjoint_max_iter=6000,
            adjoint_tol=1.0e-10,
            adjoint_damping=0.85,
        )
        loss = 0.5 * (
            torch.sum((out["v_mean"] - v_target) ** 2)
            + torch.sum((out["w_mean"] - w_target) ** 2)
            + 0.1 * torch.sum(out["psi"] ** 2)
        )
        return loss, out["coupling_regime"]

    loss0, regime = _eval_loss(theta0)
    assert regime == CANONICAL_IMPLICIT_RANS_COUPLING == "semi-coupled"
    loss0.backward()
    assert theta0.grad is not None
    g_imp = theta0.grad.detach().clone()
    assert torch.isfinite(g_imp).all()
    assert float(g_imp.abs().min().item()) > 0.0

    # Central finite differences in float64
    eps = 1.0e-5
    g_fd = torch.zeros_like(g_imp)
    with torch.no_grad():
        base = theta0.detach().clone()
        for j in range(base.numel()):
            tp = base.clone()
            tm = base.clone()
            tp[j] += eps
            tm[j] -= eps
            lp, _ = _eval_loss(tp)
            lm, _ = _eval_loss(tm)
            g_fd[j] = (lp - lm) / (2.0 * eps)

    rel_err_vec = float(torch.linalg.norm(g_imp - g_fd) / torch.linalg.norm(g_fd).clamp_min(1e-12))
    rel_err_max = float(((g_imp - g_fd).abs() / g_fd.abs().clamp_min(1e-12)).max().item())
    assert rel_err_vec < 1.0e-3, (
        f"Implicit adjoint vector rel error {rel_err_vec:.3e} >= 1e-3 (imp={g_imp.tolist()}, fd={g_fd.tolist()})"
    )
    assert rel_err_max < 1.0e-3, (
        f"Implicit adjoint component rel error {rel_err_max:.3e} >= 1e-3 "
        f"(imp={g_imp.tolist()}, fd={g_fd.tolist()})"
    )


def test_gen5_implicit_rans_config_and_tbnn_runner_integration(tmp_path: Path) -> None:
    """Verify Gen-5 YAML config, MODEL_REGISTRY entry, canonical coupling label, and runner loop."""
    import json

    from src.pipelines.tbnn_config import load_tbnn_config
    from src.pipelines.tbnn_runner import train_tbnn

    assert "implicit_rans_tbnn" in MODEL_REGISTRY
    repo_root = Path(__file__).resolve().parents[2]
    cfg_path = (
        repo_root / "configs" / "turbulence" / "gen5_differentiable" / "implicit_rans_duct_synthetic.yaml"
    )
    cfg = load_tbnn_config(cfg_path)
    assert cfg.model.name == "implicit_rans_tbnn"
    assert cfg.training.coupling_regime == "semi-coupled"
    assert cfg.training.solver_in_the_loop is True

    # Fast 2-epoch smoke integration on CPU (17x17 mesh)
    cfg.training.epochs = 2
    cfg.training.log_every = 1
    cfg.training.implicit_solver_max_iter = 400
    cfg.training.implicit_adjoint_max_iter = 400
    cfg.training.aposteriori_max_iter = 600
    out_dir, metrics = train_tbnn(cfg, device_str="cpu", run_dir=tmp_path / "gen5_smoke", skip_eval=False)

    assert metrics is not None
    assert metrics["coupling_regime"] == "semi-coupled"
    assert metrics["solver_in_the_loop"] is True
    case_ap = metrics["cases"]["synthetic_duct_Re2000"]["aposteriori_secondary_flow"]
    assert case_ap["coupling_regime"] == "semi-coupled"

    hist = json.loads((out_dir / "history.json").read_text(encoding="utf-8"))
    assert len(hist) == 2
    assert all("vel_aposteriori_mse" in row and math.isfinite(row["vel_aposteriori_mse"]) for row in hist)
