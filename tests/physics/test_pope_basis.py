"""Mathematical verification of Pope (1975) invariants, tensor basis, and SO(3) equivariance."""

from __future__ import annotations

import pytest
import torch

from src.models.turbulence import BoussinesqBaseline, LingTBNN, ResidualTBNN
from src.physics.turbulence.kinematics import (
    decompose_velocity_gradient,
    from_openfoam_grad,
    nondimensionalize_strain_rotation,
)
from src.physics.turbulence.pope_basis import (
    compute_pope_invariants,
    compute_pope_tensor_basis,
)


def _random_so3(n: int, seed: int = 0) -> torch.Tensor:
    """Sample proper 3D rotation matrices Q in SO(3) (Q^T Q = I, det(Q) = +1)."""
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn((n, 3, 3), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(a)
    det = torch.linalg.det(q)
    # Flip sign of first column whenever det == -1 to guarantee det(Q) = +1
    sign = torch.where(det < 0, -1.0, 1.0).unsqueeze(-1)
    q[:, :, 0] = q[:, :, 0] * sign
    return q


def _random_incompressible_sr(n: int, seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    grad_u = torch.randn((n, 3, 3), generator=gen, dtype=torch.float64)
    return decompose_velocity_gradient(grad_u, enforce_traceless_s=True)


def test_velocity_gradient_decomposition_and_openfoam_transpose() -> None:
    torch.manual_seed(0)
    grad_u = torch.randn((16, 3, 3), dtype=torch.float64)
    s, r = decompose_velocity_gradient(grad_u, enforce_traceless_s=False)

    assert torch.allclose(s, s.transpose(-1, -2), atol=1e-14)
    assert torch.allclose(r, -r.transpose(-1, -2), atol=1e-14)
    assert torch.allclose(s + r, grad_u, atol=1e-14)

    grad_of = grad_u.transpose(-1, -2)
    assert torch.allclose(from_openfoam_grad(grad_of), grad_u, atol=1e-14)


def test_pope_basis_symmetry_tracelessness_and_invariant_signs() -> None:
    s, r = _random_incompressible_sr(64, seed=42)
    inv = compute_pope_invariants(s, r)
    basis = compute_pope_tensor_basis(s, r)

    assert inv.shape == (64, 5)
    assert basis.shape == (64, 10, 3, 3)

    # Physical signs: lambda_1 = tr(S^2) >= 0, lambda_2 = tr(R^2) <= 0
    assert torch.all(inv[:, 0] >= 0.0)
    assert torch.all(inv[:, 1] <= 0.0)

    # All 10 basis tensors must be strictly symmetric and trace-free
    sym_err = (basis - basis.transpose(-1, -2)).abs().max().item()
    traces = torch.diagonal(basis, dim1=-2, dim2=-1).sum(dim=-1)
    assert sym_err < 1e-13
    assert traces.abs().max().item() < 1e-13


def test_exact_so3_rotational_invariance_and_equivariance() -> None:
    s, r = _random_incompressible_sr(32, seed=7)
    q = _random_so3(32, seed=9)
    qt = q.transpose(-1, -2)

    s_rot = q @ s @ qt
    r_rot = q @ r @ qt

    inv = compute_pope_invariants(s, r)
    inv_rot = compute_pope_invariants(s_rot, r_rot)
    assert torch.allclose(inv, inv_rot, atol=1e-12, rtol=1e-12)

    basis = compute_pope_tensor_basis(s, r)
    basis_rot = compute_pope_tensor_basis(s_rot, r_rot)
    expected_basis_rot = q.unsqueeze(1) @ basis @ qt.unsqueeze(1)
    assert torch.allclose(basis_rot, expected_basis_rot, atol=1e-12, rtol=1e-12)

    # End-to-end neural network equivariance: b(Q S Q^T, Q R Q^T) == Q b(S, R) Q^T
    torch.manual_seed(3)
    for model in (LingTBNN(hidden_dim=16, num_layers=3).double(), ResidualTBNN(hidden_dim=16, num_blocks=2).double()):
        model.eval()
        b_orig = model(inv, basis)
        b_rot = model(inv_rot, basis_rot)
        assert torch.allclose(b_rot, q @ b_orig @ qt, atol=1e-11, rtol=1e-11)


def test_boussinesq_limit_and_residual_tbnn_anchor() -> None:
    s, r = _random_incompressible_sr(16, seed=5)
    inv = compute_pope_invariants(s, r)
    basis = compute_pope_tensor_basis(s, r)

    bous = BoussinesqBaseline(c_mu=0.09).double()
    b_bous = bous(inv, basis)
    assert torch.allclose(b_bous, -0.09 * s, atol=1e-13)

    # Zero-initialized ResidualTBNN head starts identically at Boussinesq equilibrium
    res = ResidualTBNN(hidden_dim=16, num_blocks=2, c_mu_anchor=0.09).double()
    b_res_init = res(inv, basis)
    assert torch.allclose(b_res_init, -0.09 * s, atol=1e-13)


@pytest.mark.parametrize("scaling", ["ling2016", "wu2018"])
def test_nondimensionalization_modes(scaling: str) -> None:
    s, r = _random_incompressible_sr(24, seed=11)
    k = torch.full((24,), 0.05, dtype=torch.float64)
    eps = torch.full((24,), 0.02, dtype=torch.float64)
    s_hat, r_hat = nondimensionalize_strain_rotation(s, r, k, eps, scaling=scaling, max_norm=5.0)
    assert torch.isfinite(s_hat).all()
    assert torch.isfinite(r_hat).all()
    if scaling == "wu2018":
        assert torch.linalg.matrix_norm(s_hat, ord="fro").max().item() <= 1.0 + 1e-12
        assert torch.linalg.matrix_norm(r_hat, ord="fro").max().item() <= 1.0 + 1e-12
