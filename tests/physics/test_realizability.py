"""Tests for Reynolds stress realizability, Lumley/Banerjee barycentric map, and projection."""

from __future__ import annotations

import math

import pytest
import torch

from src.models.turbulence import (
    BoussinesqBaseline,
    DeepEnsembleTBNN,
    HeteroscedasticTBNN,
    LingTBNN,
    ResidualTBNN,
    Wu2019OptimalNutTBNN,
)
from src.physics.turbulence.realizability import (
    anisotropy_eigenvalues,
    anisotropy_eigenvalues_analytical,
    anisotropy_from_reynolds_stress,
    barycentric_coordinates,
    barycentric_triangle_xy,
    is_realizable,
    project_realizable,
    realizability_penalty_loss,
    realizability_violation_rate,
    reynolds_stress_from_anisotropy,
    soft_lumley_realizable_map,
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


def _sample_haar_o3(
    n: int,
    *,
    det_sign: float,
    dtype: torch.dtype,
    seed: int,
) -> torch.Tensor:
    """Sample orthogonal matrices in O(3) via Mezzadri (2007) Haar-measure QR correction."""
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn((n, 3, 3), dtype=dtype, generator=gen)
    q, r = torch.linalg.qr(z)
    diag_r = torch.diagonal(r, dim1=-2, dim2=-1)
    signs = torch.where(diag_r < 0, -torch.ones_like(diag_r), torch.ones_like(diag_r))
    q = q * signs.unsqueeze(-2)
    det_q = torch.linalg.det(q)
    flip = (det_q * det_sign) < 0
    q = q.clone()
    q[flip, :, 0] *= -1.0
    return q


@pytest.mark.parametrize("mode", ["tanh", "rational"])
@pytest.mark.parametrize("smooth_beta", [20.0, None])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_soft_lumley_realizable_map_extreme_tensors_and_small_limit(
    mode: str,
    smooth_beta: float | None,
    dtype: torch.dtype,
) -> None:
    """Verify 0% Lumley violations for ||b||_F ~ 1e3, symmetry, zero trace, and lim_{r->0} alpha=1."""
    gen = torch.Generator().manual_seed(123)
    raw = torch.randn((512, 3, 3), dtype=dtype, generator=gen)
    # Rescale batch to extreme Frobenius norms around ~1e3 (and include asymmetric/trace drift)
    fro = torch.linalg.matrix_norm(raw, ord="fro", dim=(-2, -1)).clamp_min(1e-6)
    b_extreme = raw * (1.0e3 / fro).unsqueeze(-1).unsqueeze(-1)

    b_real = soft_lumley_realizable_map(b_extreme, mode=mode, smooth_beta=smooth_beta)
    assert b_real.dtype == dtype
    assert torch.isfinite(b_real).all()
    assert realizability_violation_rate(b_real) == 0.0

    sym_err = (b_real - b_real.transpose(-1, -2)).abs().max().item()
    tr_err = torch.diagonal(b_real, dim1=-2, dim2=-1).sum(dim=-1).abs().max().item()
    tol = 1e-13 if dtype == torch.float64 else 1e-6
    assert sym_err <= tol
    assert tr_err <= tol

    eigs = anisotropy_eigenvalues_analytical(b_real)
    assert eigs[..., -1].min().item() >= -1.0 / 3.0 - tol
    assert eigs[..., 0].max().item() <= 2.0 / 3.0 + tol

    # Small-tensor limit: lim_{r -> 0} alpha(r) == 1 (exact identity on Sym_0) and b=0 -> 0
    b_zero = torch.zeros((4, 3, 3), dtype=dtype)
    assert torch.equal(
        soft_lumley_realizable_map(b_zero, mode=mode, smooth_beta=smooth_beta), b_zero
    )
    b_sym = 0.5 * (raw[:32] + raw[:32].transpose(-1, -2))
    eye = torch.eye(3, dtype=dtype)
    b_dev_tiny = (
        b_sym - (torch.diagonal(b_sym, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) / 3.0) * eye
    ) * 1.0e-5
    b_tiny_mapped = soft_lumley_realizable_map(b_dev_tiny, mode=mode, smooth_beta=smooth_beta)
    rel_tol = 1e-7 if dtype == torch.float64 else 1e-5
    assert torch.allclose(b_tiny_mapped, b_dev_tiny, rtol=rel_tol, atol=1e-12 if dtype == torch.float64 else 1e-8)


@pytest.mark.parametrize("mode", ["tanh", "rational"])
@pytest.mark.parametrize("smooth_beta", [20.0, None])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_soft_lumley_realizable_map_o3_equivariance_haar_mezzadri(
    mode: str,
    smooth_beta: float | None,
    dtype: torch.dtype,
) -> None:
    """Verify exact static O(3) equivariance f(Q b Q^T) = Q f(b) Q^T for det Q = +1 and -1."""
    gen = torch.Generator().manual_seed(42)
    b_mid = torch.randn((32, 3, 3), dtype=dtype, generator=gen)
    b_ext = torch.randn((32, 3, 3), dtype=dtype, generator=gen) * 500.0
    b_shear = torch.zeros((8, 3, 3), dtype=dtype)
    b_shear[:, 0, 1] = torch.linspace(0.05, 50.0, 8, dtype=dtype)
    b_shear[:, 1, 0] = b_shear[:, 0, 1]
    b_batch = torch.cat([b_mid, b_ext, b_shear], dim=0)

    atol = 1e-12 if dtype == torch.float64 else 1e-5
    for det_sign, seed in ((1.0, 7), (-1.0, 19)):
        q = _sample_haar_o3(b_batch.shape[0], det_sign=det_sign, dtype=dtype, seed=seed)
        qt = q.transpose(-1, -2)
        eye = torch.eye(3, dtype=dtype).expand_as(q)
        assert torch.allclose(q @ qt, eye, atol=1e-13 if dtype == torch.float64 else 1e-6)
        assert torch.allclose(
            torch.linalg.det(q),
            torch.full((b_batch.shape[0],), det_sign, dtype=dtype),
            atol=1e-12 if dtype == torch.float64 else 1e-5,
        )

        f_b = soft_lumley_realizable_map(b_batch, mode=mode, smooth_beta=smooth_beta)
        f_rot = soft_lumley_realizable_map(q @ b_batch @ qt, mode=mode, smooth_beta=smooth_beta)
        rot_f = q @ f_b @ qt
        assert torch.allclose(f_rot, rot_f, atol=atol)


@pytest.mark.parametrize("mode", ["tanh", "rational"])
def test_soft_lumley_realizable_map_gradcheck_and_degenerate_states(mode: str) -> None:
    """Verify exact finite gradients via gradcheck across generic, isotropic, shear, and boundary states."""
    torch.manual_seed(11)

    def fn(x: torch.Tensor) -> torch.Tensor:
        return soft_lumley_realizable_map(x, mode=mode, smooth_beta=20.0)

    # 1. Generic non-degenerate tensors (both interior and strongly unrealizable)
    b_gen = (torch.randn((4, 3, 3), dtype=torch.float64) * 2.5).requires_grad_(True)
    assert torch.autograd.gradcheck(fn, (b_gen,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # 2. Degenerate isotropic 3C state (lambda_1 = lambda_2 = lambda_3 = 0)
    b_iso = torch.zeros((2, 3, 3), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fn, (b_iso,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # 3. Pure shear state (lambda = (+gamma, 0, -gamma))
    b_shear = torch.zeros((2, 3, 3), dtype=torch.float64)
    b_shear[0, 0, 1] = b_shear[0, 1, 0] = 0.25
    b_shear[1, 0, 1] = b_shear[1, 1, 0] = 2.0
    b_shear.requires_grad_(True)
    assert torch.autograd.gradcheck(fn, (b_shear,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # 4. Lumley triangle boundary states (2C edge interior, 2C vertex, 1C vertex, unrealizable)
    b_boundary = torch.stack(
        [
            torch.diag(torch.tensor([0.4, -1.0 / 15.0, -1.0 / 3.0], dtype=torch.float64)),
            torch.diag(torch.tensor([1.0 / 6.0, 1.0 / 6.0, -1.0 / 3.0], dtype=torch.float64)),
            torch.diag(torch.tensor([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], dtype=torch.float64)),
            torch.diag(torch.tensor([1.0, -0.5, -0.5], dtype=torch.float64)),
            torch.diag(torch.tensor([0.5, 0.5, -1.0], dtype=torch.float64)),
        ],
        dim=0,
    ).requires_grad_(True)
    assert torch.autograd.gradcheck(fn, (b_boundary,), eps=1e-6, atol=1e-5, rtol=1e-3)

    # 5. Finite gradients on extreme ||b||_F ~ 1e3 and degenerate states in both float32 and float64
    for dtype in (torch.float32, torch.float64):
        b_ext = torch.stack(
            [
                torch.zeros((3, 3), dtype=dtype),
                torch.diag(torch.tensor([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], dtype=dtype)),
                torch.diag(torch.tensor([1.0 / 6.0, 1.0 / 6.0, -1.0 / 3.0], dtype=dtype)),
                torch.diag(torch.tensor([1200.0, -400.0, -800.0], dtype=dtype)),
            ],
            dim=0,
        ).requires_grad_(True)
        out = soft_lumley_realizable_map(b_ext, mode=mode, smooth_beta=20.0)
        loss = (out**2).sum()
        loss.backward()
        assert b_ext.grad is not None
        assert torch.isfinite(b_ext.grad).all()


def test_tbnn_realizability_mode_and_backward_compatibility() -> None:
    """Verify realizability_mode across BaseTBNN subclasses without altering Gen 0/Gen 1 defaults."""
    torch.manual_seed(0)
    inv = torch.randn((16, 5), dtype=torch.float64)
    raw_basis = torch.randn((16, 10, 3, 3), dtype=torch.float64) * 200.0
    basis = 0.5 * (raw_basis + raw_basis.transpose(-1, -2))
    eye = torch.eye(3, dtype=torch.float64)
    tr = torch.diagonal(basis, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    basis = basis - (tr / 3.0) * eye

    # Baseline Exception: Gen 0 and Gen 1 keep default realizability_mode="none"
    for baseline in (BoussinesqBaseline().double(), LingTBNN(hidden_dim=16, num_layers=2).double()):
        assert baseline.realizability_mode == "none"
        b_raw = baseline(inv, basis)
        b_proj = baseline(inv, basis, enforce_realizability=True)
        b_proj_explicit = baseline(inv, basis, realizability_mode="project")
        b_hard = baseline(inv, basis, realizability_mode="hard_spectral")
        assert torch.allclose(b_proj, b_proj_explicit, atol=1e-13)
        assert torch.allclose(b_proj, project_realizable(b_raw), atol=1e-13)
        assert torch.allclose(b_hard, soft_lumley_realizable_map(b_raw), atol=1e-13)
        assert realizability_violation_rate(b_hard) == 0.0

    # Modern subclasses support realizability_mode="hard_spectral" by construction
    models = (
        ResidualTBNN(hidden_dim=16, num_blocks=2, realizability_mode="hard_spectral").double(),
        Wu2019OptimalNutTBNN(
            n_invariants=5, hidden_dim=16, num_blocks=2, realizability_mode="hard_spectral"
        ).double(),
        HeteroscedasticTBNN(
            n_invariants=5, hidden_dim=16, num_blocks=2, realizability_mode="hard_spectral"
        ).double(),
        DeepEnsembleTBNN(
            n_invariants=5,
            hidden_dim=16,
            num_blocks=2,
            ensemble_size=2,
            realizability_mode="hard_spectral",
        ).double(),
    )
    for model in models:
        assert model.realizability_mode == "hard_spectral"
        b_hard = model(inv, basis)
        assert realizability_violation_rate(b_hard) == 0.0
        # Backward-compatible enforce_realizability=True keeps hard_spectral
        assert torch.allclose(model(inv, basis, enforce_realizability=True), b_hard, atol=1e-13)
        # Explicit realizability_mode="none" exposes pre-map raw tensor
        b_raw = model(inv, basis, realizability_mode="none")
        assert torch.allclose(soft_lumley_realizable_map(b_raw), b_hard, atol=1e-13)

        # Differentiable training step through hard_spectral produces finite gradients
        model.zero_grad()
        loss = (b_hard**2).mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)

    # UQ predict_with_uncertainty respects realizability_mode="hard_spectral"
    ens = models[-1]
    assert isinstance(ens, DeepEnsembleTBNN)
    uq = ens.predict_with_uncertainty(inv, basis)
    assert realizability_violation_rate(uq.mean) == 0.0
