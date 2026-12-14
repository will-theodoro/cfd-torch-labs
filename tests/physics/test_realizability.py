"""Tests for Reynolds stress realizability, Lumley/Banerjee barycentric map, and projection."""

from __future__ import annotations

import math

import torch

from src.physics.turbulence.realizability import (
    anisotropy_eigenvalues,
    anisotropy_eigenvalues_analytical,
    anisotropy_from_reynolds_stress,
    barycentric_coordinates,
    barycentric_triangle_xy,
    is_realizable,
    project_realizable,
    realizability_penalty_loss,
    reynolds_stress_from_anisotropy,
)


def test_barycentric_triangle_canonical_vertices() -> None:
    b_1c = torch.diag(torch.tensor([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], dtype=torch.float64))
    b_2c = torch.diag(torch.tensor([1.0 / 6.0, 1.0 / 6.0, -1.0 / 3.0], dtype=torch.float64))
    b_3c = torch.zeros((3, 3), dtype=torch.float64)
    stack = torch.stack([b_1c, b_2c, b_3c], dim=0)

    assert torch.all(is_realizable(stack))

    coords = barycentric_coordinates(stack)
    expected_coords = torch.eye(3, dtype=torch.float64)
    assert torch.allclose(coords, expected_coords, atol=1e-12)

    xy = barycentric_triangle_xy(stack)
    expected_xy = torch.tensor(
        [[1.0, 0.0], [0.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]], dtype=torch.float64
    )
    assert torch.allclose(xy, expected_xy, atol=1e-12)


def test_project_realizable_contracts_unrealizable_and_preserves_valid() -> None:
    b_valid = torch.diag(torch.tensor([0.2, -0.05, -0.15], dtype=torch.float64))
    b_invalid = torch.diag(torch.tensor([1.2, -0.4, -0.8], dtype=torch.float64))
    batch = torch.stack([b_valid, b_invalid], dim=0)

    mask_before = is_realizable(batch)
    assert mask_before.tolist() == [True, False]

    projected = project_realizable(batch)
    assert torch.all(is_realizable(projected))
    assert torch.allclose(projected[0], b_valid, atol=1e-12)

    # Trace-free & symmetric after projection
    traces = torch.diagonal(projected, dim1=-2, dim2=-1).sum(dim=-1)
    assert traces.abs().max().item() < 1e-12
    eigs = anisotropy_eigenvalues(projected[1])
    assert eigs.min().item() >= -1.0 / 3.0 - 1e-9
    assert eigs.max().item() <= 2.0 / 3.0 + 1e-9


def test_realizability_penalty_loss_is_differentiable() -> None:
    b_valid = torch.zeros((4, 3, 3), dtype=torch.float64)
    assert realizability_penalty_loss(b_valid).item() == 0.0

    b_bad = torch.diag(torch.tensor([1.0, -0.2, -0.8], dtype=torch.float64)).unsqueeze(0)
    b_bad.requires_grad_(True)
    loss = realizability_penalty_loss(b_bad)
    assert loss.item() > 0.0
    loss.backward()
    assert b_bad.grad is not None
    assert torch.isfinite(b_bad.grad).all()
    assert b_bad.grad.abs().sum().item() > 0.0


def test_reynolds_stress_anisotropy_roundtrip() -> None:
    # Construct PSD Reynolds stress tensor R = A A^T
    torch.manual_seed(0)
    a = torch.randn((8, 3, 3), dtype=torch.float64)
    r_stress = a @ a.transpose(-1, -2)
    k = 0.5 * torch.diagonal(r_stress, dim1=-2, dim2=-1).sum(dim=-1)

    b = anisotropy_from_reynolds_stress(r_stress, k=k)
    assert torch.all(is_realizable(b))
    r_reconstructed = reynolds_stress_from_anisotropy(b, k=k)
    assert torch.allclose(r_reconstructed, r_stress, atol=1e-12)


def test_analytical_3x3_eigenvalues_parity_o3_and_degenerate_gradients() -> None:
    """Verify closed-form 3x3 eigensolver in float32/float64: parity, O(3), and NaN-free grads."""
    torch.manual_seed(0)
    for dtype, atol in ((torch.float64, 1e-13), (torch.float32, 1e-6)):
        raw = torch.randn((64, 3, 3), dtype=dtype)
        sym = 0.5 * (raw + raw.transpose(-1, -2))
        eigs_ref = torch.flip(torch.linalg.eigvalsh(sym), dims=(-1,))
        eigs_ana = anisotropy_eigenvalues_analytical(sym)
        assert eigs_ana.dtype == dtype
        assert torch.allclose(eigs_ana, eigs_ref, atol=atol)

        # Static O(3) invariance (proper rotation + reflection)
        q, _ = torch.linalg.qr(torch.randn((3, 3), dtype=dtype))
        q_refl = q.clone()
        q_refl[:, 0] *= -1.0
        for rot in (q, q_refl):
            sym_rot = rot @ sym @ rot.transpose(-1, -2)
            assert torch.allclose(anisotropy_eigenvalues_analytical(sym_rot), eigs_ana, atol=atol)

    # Exact gradcheck in float64 on non-degenerate symmetric tensors
    a_gc = torch.randn((4, 3, 3), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(anisotropy_eigenvalues_analytical, (a_gc,), eps=1e-6, atol=1e-8)

    # Degenerate states (3C isotropic, 1C/2C axisymmetric, unrealizable axisymmetric): finite grads
    for diag in (
        [0.0, 0.0, 0.0],
        [2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0],
        [1.0 / 6.0, 1.0 / 6.0, -1.0 / 3.0],
        [1.0, -0.5, -0.5],
        [0.5, 0.5, -1.0],
    ):
        b_deg = torch.diag(torch.tensor(diag, dtype=torch.float64)).unsqueeze(0).requires_grad_(True)
        eigs = anisotropy_eigenvalues_analytical(b_deg)
        loss = (torch.relu(-1.0 / 3.0 - eigs) ** 2 + torch.relu(eigs - 2.0 / 3.0) ** 2).mean()
        loss.backward()
        assert b_deg.grad is not None
        assert torch.isfinite(b_deg.grad).all()
