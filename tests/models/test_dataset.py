"""Tests for collocation and boundary sampling."""

from __future__ import annotations

import pytest
import torch

from src.data.pinn_sampler import (
    make_evaluation_grid,
    sample_boundary_points,
    sample_collocation_points,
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
