"""Phase 2 Verification Gate: float64 SpaRTA exact recovery, SO(3) equivariance, and R_k tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.core.registry import MODEL_REGISTRY
from src.models.turbulence.sparta2020 import (
    SpaRTAClosure,
    build_polynomial_library,
    stlsq_solve,
)
from src.physics.turbulence.frozen_rans import (
    compute_boussinesq_production,
    compute_frozen_rans_rk_target,
    compute_tke_production,
)
from src.physics.turbulence.kinematics import (
    decompose_velocity_gradient,
    nondimensionalize_strain_rotation,
)
from src.physics.turbulence.pope_basis import (
    compute_pope_invariants,
    compute_pope_tensor_basis,
    normalize_invariants,
)
from src.physics.turbulence.realizability import is_realizable


def _random_so3(seed: int, dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(3, 3, generator=gen, dtype=dtype)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diagonal(r))
    d = torch.where(d == 0, torch.ones_like(d), d)
    q = q * d.unsqueeze(0)
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _synthetic_3d_flow(n: int, seed: int, dtype: torch.dtype):
    gen = torch.Generator().manual_seed(seed)
    grad_u = torch.randn(n, 3, 3, generator=gen, dtype=dtype) * 2.0
    tr = torch.diagonal(grad_u, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True) / 3.0
    grad_u = grad_u - tr.unsqueeze(-1) * torch.eye(3, dtype=dtype)
    # Include degenerate pure-shear cells at the tail
    grad_u[-8:] = 0.0
    grad_u[-8:, 0, 1] = torch.linspace(0.5, 10.0, 8, dtype=dtype)
    k = torch.rand(n, generator=gen, dtype=dtype) * 1.5 + 0.05
    eps = torch.rand(n, generator=gen, dtype=dtype) * 3.0 + 0.1
    return grad_u, k, eps


def test_stlsq_exact_synthetic_support_and_coefficient_recovery_float64() -> None:
    """Verify STLSQ recovers exact sparse support and coefficients to < 1e-10 in float64."""
    grad_u, k, eps = _synthetic_3d_flow(512, seed=101, dtype=torch.float64)
    s, r = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    sh, rh = nondimensionalize_strain_rotation(s, r, k, eps, scaling="wu2018")
    inv = normalize_invariants(compute_pope_invariants(sh, rh), mode="signed_log")
    basis = compute_pope_tensor_basis(sh, rh)

    # Plant exact sparse polynomial ground truth over Pope-5 degree-2 library (21 terms):
    #   exponents[0] = 1, exponents[1] = I1, exponents[2] = I2, exponents[6] = I1^2, exponents[7] = I1*I2
    model_true = SpaRTAClosure(
        n_invariants=5,
        n_basis=10,
        poly_degree=2,
        basis_indices=(0, 1, 2, 3),
        c_mu_anchor=0.0,
    )
    c_true = torch.zeros_like(model_true.anisotropy_coeffs)
    c_true[0, 0] = -0.09       # -0.09 * 1 * T^(1)
    c_true[0, 1] = 0.045       # +0.045 * I1 * T^(1)
    c_true[1, 0] = 0.12        # +0.12 * 1 * T^(2)
    c_true[1, 2] = -0.07       # -0.07 * I2 * T^(2)
    c_true[2, 6] = 0.08        # +0.08 * I1^2 * T^(3)
    c_true[3, 7] = -0.05       # -0.05 * I1*I2 * T^(4)
    model_true.anisotropy_coeffs.copy_(c_true)

    rk_true = torch.zeros_like(model_true.rk_coeffs)
    rk_true[0] = 0.012
    rk_true[1] = 0.015
    rk_true[2] = -0.008
    model_true.rk_coeffs.copy_(rk_true)

    b_target = model_true(inv, basis, enforce_realizability=False)
    rk_target = model_true.predict_rk_dimless(inv, clamp=False)

    discovered = SpaRTAClosure(
        n_invariants=5,
        n_basis=10,
        poly_degree=2,
        basis_indices=(0, 1, 2, 3),
        c_mu_anchor=0.0,
    )
    summary = discovered.fit(
        inv,
        basis,
        b_target,
        rk_target,
        threshold_b=1.0e-3,
        threshold_rk=1.0e-3,
        ridge_alpha=0.0,
        max_iter=20,
    )

    # Exact active support recovery (6 terms in b, 3 terms in R_k)
    assert summary.n_active_b == 6
    assert summary.n_active_rk == 3
    assert torch.equal(
        discovered.anisotropy_coeffs.abs() > 1.0e-12,
        c_true.abs() > 1.0e-12,
    )
    assert torch.equal(
        discovered.rk_coeffs.abs() > 1.0e-12,
        rk_true.abs() > 1.0e-12,
    )

    err_b = float((discovered.anisotropy_coeffs - c_true).abs().max().item())
    err_rk = float((discovered.rk_coeffs - rk_true).abs().max().item())
    assert err_b < 1.0e-10, f"Anisotropy coefficient recovery error {err_b:.3e} >= 1e-10"
    assert err_rk < 1.0e-10, f"R_k coefficient recovery error {err_rk:.3e} >= 1e-10"
    assert summary.train_rmse_b < 1.0e-12
    assert summary.train_rmse_rk < 1.0e-12

    sym = discovered.to_symbolic_expressions()
    assert sym["n_active_b"] == 6
    assert sym["n_active_rk"] == 3
    assert "T^(1)" in sym["anisotropy_text"] and "T^(4)" in sym["anisotropy_text"]
    assert "R_k =" in sym["rk_text"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sparta_so3_equivariance_symmetry_tracelessness_and_realizability(dtype: torch.dtype) -> None:
    """Verify exact SO(3) equivariance (< 1e-11 in float64), symmetry, tracelessness, and realizability."""
    grad_u, k, eps = _synthetic_3d_flow(64, seed=202, dtype=dtype)
    q = _random_so3(seed=303, dtype=dtype)
    grad_u_rot = torch.einsum("ab,...bc,dc->...ad", q, grad_u, q)

    model = MODEL_REGISTRY.get("sparta_closure")(
        n_invariants=5,
        n_basis=10,
        poly_degree=2,
        basis_indices=(0, 1, 2, 3),
        c_mu_anchor=0.09,
    )
    assert isinstance(model, SpaRTAClosure)
    with torch.no_grad():
        model.anisotropy_coeffs[0, 1] = 0.05
        model.anisotropy_coeffs[1, 0] = 0.15
        model.anisotropy_coeffs[2, 2] = -0.10
        model.anisotropy_coeffs[3, 0] = 0.08
        model.rk_coeffs[0] = 0.010
        model.rk_coeffs[1] = 0.012

    def _eval(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s, r = decompose_velocity_gradient(gu, enforce_traceless_s=True)
        sh, rh = nondimensionalize_strain_rotation(s, r, k, eps, scaling="wu2018")
        inv = normalize_invariants(compute_pope_invariants(sh, rh), mode="signed_log")
        basis = compute_pope_tensor_basis(sh, rh)
        b_pred = model(inv, basis, enforce_realizability=True)
        rk = model.predict_rk(inv, k, eps / (0.09 * k), clamp=True)
        return b_pred, rk

    b, rk = _eval(grad_u)
    b_rot, rk_rot = _eval(grad_u_rot)
    b_expected = torch.einsum("ab,...bc,dc->...ad", q, b, q)

    tol_eq = 1.0e-11 if dtype == torch.float64 else 1.0e-5
    tol_sym = 1.0e-12 if dtype == torch.float64 else 1.0e-6

    eq_err = float((b_rot - b_expected).abs().max().item())
    rk_err = float((rk_rot - rk).abs().max().item())
    sym_err = float((b - b.transpose(-1, -2)).abs().max().item())
    tr_err = float(torch.diagonal(b, dim1=-2, dim2=-1).sum(dim=-1).abs().max().item())

    assert eq_err < tol_eq, f"SO(3) equivariance failed ({dtype}): {eq_err:.3e}"
    assert rk_err < tol_eq, f"R_k SO(3) invariance failed ({dtype}): {rk_err:.3e}"
    assert sym_err < tol_sym
    assert tr_err < tol_sym
    assert bool(is_realizable(b, tol=1.0e-6).all().item())


def test_frozen_rans_rk_operators_invariance_and_positivity_guard() -> None:
    """Verify k-corrective frozen-RANS targets are SO(3)-invariant and strictly dissipation-bounded."""
    grad_u, k_r, eps_r = _synthetic_3d_flow(32, seed=404, dtype=torch.float64)
    beta_star = 0.09
    omega_r = eps_r / (beta_star * k_r)
    k_d = 1.6 * k_r
    s, _ = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    nut_r = beta_star * k_r**2 / eps_r
    b_d = -0.07 * (k_r / eps_r).unsqueeze(-1).unsqueeze(-1) * s

    r_k_def, rk_def = compute_frozen_rans_rk_target(
        grad_u, k_r, k_d, omega_r, beta_star=beta_star, mode="k_deficit_ratio"
    )
    # Exact analytical equilibrium lift: r_k = (0.09 / 2) * (1 - 1 / 1.6) = 0.016875
    expected_r_k = 0.5 * beta_star * (1.0 - 1.0 / 1.6)
    assert float((r_k_def - expected_r_k).abs().max().item()) < 1.0e-14
    assert float((rk_def - 2.0 * k_d * omega_r * r_k_def).abs().max().item()) < 1.0e-14
    assert bool((2.0 * r_k_def < beta_star).all().item())

    # Production defect mode SO(3) invariance
    q = _random_so3(seed=505, dtype=torch.float64)
    gu_rot = torch.einsum("ab,...bc,dc->...ad", q, grad_u, q)
    bd_rot = torch.einsum("ab,...bc,dc->...ad", q, b_d, q)
    r_k_p, _ = compute_frozen_rans_rk_target(
        grad_u, k_r, k_d, omega_r, b_dns=b_d, nut_rans=nut_r, mode="production_defect"
    )
    r_k_p_rot, _ = compute_frozen_rans_rk_target(
        gu_rot, k_r, k_d, omega_r, b_dns=bd_rot, nut_rans=nut_r, mode="production_defect"
    )
    assert float((r_k_p - r_k_p_rot).abs().max().item()) < 1.0e-12

    # Sanity checks on helper production functions
    assert float(compute_boussinesq_production(nut_r, s).min().item()) >= 0.0
    assert float(compute_tke_production(b_d, s, k_d).min().item()) >= 0.0

    with pytest.raises(ValueError, match="strictly less than beta_star/2"):
        compute_frozen_rans_rk_target(grad_u, k_r, k_d, omega_r, rk_clip_max=0.05)


def test_sparta_json_and_cpp_export(tmp_path: Path) -> None:
    """Verify JSON ABI v1.1 and standalone C++17 header export integrity."""
    model = SpaRTAClosure(n_invariants=5, n_basis=10, poly_degree=2, basis_indices=(0, 1, 2, 3))
    with torch.no_grad():
        model.anisotropy_coeffs[0, 0] = -0.09
        model.anisotropy_coeffs[1, 1] = 0.08
        model.rk_coeffs[0] = 0.015

    json_path = model.export_sparta_json(tmp_path / "sparta.json")
    cpp_path = model.export_cpp_header(tmp_path / "sparta_closure.H")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.1"
    assert payload["model_name"] == "sparta_closure"
    assert len(payload["sparta"]["exponents"]) == model.n_poly
    assert len(payload["sparta"]["anisotropy_coeffs"]) == 4
    assert len(payload["sparta"]["rk_coeffs"]) == model.n_poly
    assert payload["sparta"]["symbolic"]["n_active_b"] == 2
    assert payload["sparta"]["symbolic"]["n_active_rk"] == 1

    cpp_txt = cpp_path.read_text(encoding="utf-8")
    assert "eval_g" in cpp_txt and "eval_rk_dimless" in cpp_txt and "std::clamp" in cpp_txt


def test_stlsq_solve_and_library_shapes() -> None:
    """Check polynomial library combinatorics and standalone stlsq_solve."""
    inv = torch.randn(64, 5, dtype=torch.float64)
    theta, exps, names = build_polynomial_library(inv, degree=2)
    # 1 + 5 + C(5+2-1, 2) = 1 + 5 + 15 = 21
    assert theta.shape == (64, 21)
    assert len(exps) == 21 and len(names) == 21
    assert names[0] == "1"

    c_true = torch.zeros(21, dtype=torch.float64)
    c_true[0] = 0.5
    c_true[3] = -1.25
    y = theta @ c_true
    c_hat = stlsq_solve(theta, y, threshold=1.0e-3, ridge_alpha=0.0)
    assert float((c_hat - c_true).abs().max().item()) < 1.0e-12
