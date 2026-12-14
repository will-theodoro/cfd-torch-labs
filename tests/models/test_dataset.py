"""Tests for collocation and boundary sampling."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.pinn_sampler import (
    make_evaluation_grid,
    sample_boundary_points,
    sample_collocation_points,
)
from src.data.turbulence_dataset import (
    TurbulenceCase,
    prepare_tbnn_features,
    sanitize_standardize_std,
)


@pytest.mark.parametrize("method", ["sobol", "lhs", "uniform"])
def test_collocation_bounds_and_reproducibility(method: str) -> None:
    device = torch.device("cpu")
    pts1 = sample_collocation_points(256, device=device, method=method, length=2.0, seed=123)
    pts2 = sample_collocation_points(256, device=device, method=method, length=2.0, seed=123)

    assert pts1.shape == (256, 2)
    assert torch.all(pts1 >= 0.0)
    assert torch.all(pts1 <= 2.0)
    assert torch.allclose(pts1, pts2)


def test_boundary_edges_are_independent_and_respect_corner_eps() -> None:
    device = torch.device("cpu")
    n = 64
    eps = 0.01
    xy_bc, uv_bc = sample_boundary_points(
        n_per_edge=n,
        device=device,
        method="sobol",
        u_lid=1.5,
        length=1.0,
        corner_eps=eps,
        seed=42,
    )

    assert xy_bc.shape == (4 * n, 2)
    assert uv_bc.shape == (4 * n, 2)

    top = xy_bc[0:n]
    bottom = xy_bc[n : 2 * n]
    left = xy_bc[2 * n : 3 * n]
    right = xy_bc[3 * n : 4 * n]

    # Edges must not reuse the exact same 1D coordinate vector
    assert not torch.allclose(top[:, 0], bottom[:, 0])
    assert not torch.allclose(left[:, 1], right[:, 1])

    # Top lid excludes corner singularities
    assert torch.all(top[:, 0] >= eps)
    assert torch.all(top[:, 0] <= 1.0 - eps)
    assert torch.allclose(top[:, 1], torch.ones(n))

    # Left/right walls exclude upper corners
    assert torch.all(left[:, 1] <= 1.0 - eps)
    assert torch.all(right[:, 1] <= 1.0 - eps)

    # Target velocities
    assert torch.allclose(uv_bc[0:n, 0], torch.full((n,), 1.5))
    assert torch.allclose(uv_bc[0:n, 1], torch.zeros(n))
    assert torch.allclose(uv_bc[n:], torch.zeros((3 * n, 2)))


def test_make_evaluation_grid_shape() -> None:
    gx, gy, xy = make_evaluation_grid(32, length=1.0)
    assert gx.shape == (32, 32)
    assert gy.shape == (32, 32)
    assert xy.shape == (1024, 2)


def _make_2d_pure_shear_case(n_points: int = 128, noise_scale: float = 1e-12) -> TurbulenceCase:
    """Build a 2D pure-shear flow where Pope lambda_3 = tr(S^3) and lambda_4 = tr(R^2 S) vanish."""
    rng = np.random.default_rng(7)
    grad_u = np.zeros((n_points, 3, 3), dtype=np.float64)
    # Varying 2D shear dU_1/dx_2 makes lambda_1, lambda_2, lambda_5 non-degenerate
    grad_u[:, 0, 1] = np.linspace(0.5, 4.0, n_points)
    # Inject tiny 1e-12 perturbation into all entries (simulates solver/float roundoff)
    grad_u += rng.normal(scale=noise_scale, size=grad_u.shape)
    k = np.full((n_points,), 0.25, dtype=np.float64)
    eps = np.full((n_points,), 0.15, dtype=np.float64)
    b_ref = np.zeros((n_points, 3, 3), dtype=np.float64)
    return TurbulenceCase(
        name="pure_shear_2d",
        reynolds=2000.0,
        grad_u=grad_u,
        k=k,
        epsilon=eps,
        b_ref=b_ref,
        geometry="channel_2d",
    )


def test_degenerate_invariant_std_sanitization_no_noise_amplification() -> None:
    """Degenerate invariants with 1e-12 noise must map std -> 1.0 and avoid 1e6 amplification."""
    case = _make_2d_pure_shear_case(n_points=128, noise_scale=1e-12)
    ds, stats = prepare_tbnn_features(
        [case],
        scaling="ling2016",
        invariant_set="pope5",
        invariant_norm="rational",
        standardize=True,
        standardize_stats=None,
        dtype=torch.float64,
    )
    inv_final = ds.tensors[0]
    assert torch.isfinite(inv_final).all()

    # lambda_3 (idx 2) and lambda_4 (idx 3) are identically zero in 2D pure shear up to 1e-12 noise
    for idx in (2, 3):
        assert stats["std"][idx] == 1.0
        assert inv_final[:, idx].abs().max().item() < 1e-10

    # Non-degenerate invariants (lambda_1, lambda_2) remain genuinely standardized
    for idx in (0, 1):
        assert stats["std"][idx] != 1.0
        assert abs(inv_final[:, idx].std().item() - 1.0) < 1e-6


def test_legacy_standardize_stats_zero_and_floor_fallback() -> None:
    """Legacy standardize_stats with std=0.0 or std=1e-6 must fall back cleanly to 1.0."""
    raw = torch.tensor([0.25, 0.0, 1e-6, 1e-9, 0.5], dtype=torch.float64)
    sanitized = sanitize_standardize_std(raw)
    assert sanitized.tolist() == [0.25, 1.0, 1.0, 1.0, 0.5]

    case = _make_2d_pure_shear_case(n_points=64, noise_scale=1e-12)
    legacy_stats = {
        "invariant_set": "pope5",
        "mean": [0.5, -0.5, 0.0, 0.0, 0.25],
        "std": [0.3, 0.3, 0.0, 1e-6, 0.2],
    }
    ds, returned_stats = prepare_tbnn_features(
        [case],
        scaling="ling2016",
        invariant_set="pope5",
        invariant_norm="rational",
        standardize=True,
        standardize_stats=legacy_stats,
        dtype=torch.float64,
    )
    inv_final = ds.tensors[0]
    assert torch.isfinite(inv_final).all()
    assert returned_stats["std"] == [0.3, 0.3, 1.0, 1.0, 0.2]
    assert inv_final[:, 2].abs().max().item() < 1e-10
    assert inv_final[:, 3].abs().max().item() < 1e-10
