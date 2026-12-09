"""Collocation, boundary, and grid sampling utilities for 2D lid-driven cavity."""

from __future__ import annotations

import numpy as np
import torch


def _sample_1d(
    n: int,
    method: str,
    low: float,
    high: float,
    dtype: torch.dtype,
    seed: int | None = None,
) -> torch.Tensor:
    """Sample 1D coordinates in [low, high] using Sobol, LHS, or uniform RNG."""
    span = high - low
    if method == "sobol":
        engine = torch.quasirandom.SobolEngine(dimension=1, scramble=True, seed=seed)
        unit = engine.draw(n, dtype=dtype)
    elif method == "lhs":
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(seed)
        u = torch.rand((n, 1), generator=gen, dtype=dtype)
        perm = torch.randperm(n, generator=gen).to(dtype).unsqueeze(1)
        unit = (perm + u) / n
    elif method == "uniform":
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(seed)
        unit = torch.rand((n, 1), generator=gen, dtype=dtype)
    else:
        raise ValueError(f"Unsupported sampling method: {method!r}")

    return low + span * unit


def sample_collocation_points(
    n_points: int,
    device: torch.device,
    method: str = "sobol",
    length: float = 1.0,
    seed: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample interior collocation points in [0, length]^2.

    Supports low-discrepancy Sobol sequences, Latin Hypercube Sampling (LHS),
    and uniform Monte Carlo sampling.
    """
    if method == "sobol":
        engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
        pts = engine.draw(n_points, dtype=dtype)
    elif method == "lhs":
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(seed)
        cols = []
        for _ in range(2):
            u = torch.rand(n_points, generator=gen, dtype=dtype)
            perm = torch.randperm(n_points, generator=gen).to(dtype)
            cols.append((perm + u) / n_points)
        pts = torch.stack(cols, dim=1)
    elif method == "uniform":
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(seed)
        pts = torch.rand((n_points, 2), generator=gen, dtype=dtype)
    else:
        raise ValueError(f"Unsupported sampling method: {method!r}. Use 'sobol', 'lhs', 'uniform'.")

    return (pts * length).to(device=device, dtype=dtype)


def sample_boundary_points(
    n_per_edge: int,
    device: torch.device,
    method: str = "sobol",
    u_lid: float = 1.0,
    length: float = 1.0,
    corner_eps: float = 1.0e-3,
    seed: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample independent boundary coordinates and target velocities on all 4 cavity walls.

    Top lid (y = L) excludes ``corner_eps`` near x = 0 and x = L, and vertical walls
    exclude ``corner_eps`` near y = L to avoid contradictory Dirichlet constraints at
    the lid-wall corner singularities (0, L) and (L, L).
    """
    eps = corner_eps * length
    seeds = [None if seed is None else seed + 101 * (i + 1) for i in range(4)]

    s_top = _sample_1d(n_per_edge, method, eps, length - eps, dtype=dtype, seed=seeds[0])
    s_bottom = _sample_1d(n_per_edge, method, 0.0, length, dtype=dtype, seed=seeds[1])
    s_left = _sample_1d(n_per_edge, method, 0.0, length - eps, dtype=dtype, seed=seeds[2])
    s_right = _sample_1d(n_per_edge, method, 0.0, length - eps, dtype=dtype, seed=seeds[3])

    zeros = torch.zeros((n_per_edge, 1), dtype=dtype)
    lengths = torch.full((n_per_edge, 1), length, dtype=dtype)

    top = torch.cat([s_top, lengths], dim=1)
    bottom = torch.cat([s_bottom, zeros], dim=1)
    left = torch.cat([zeros, s_left], dim=1)
    right = torch.cat([lengths, s_right], dim=1)

    uv_top = torch.cat([torch.full((n_per_edge, 1), u_lid, dtype=dtype), zeros], dim=1)
    uv_wall = torch.zeros((n_per_edge, 2), dtype=dtype)

    xy_bc = torch.cat([top, bottom, left, right], dim=0).to(device=device, dtype=dtype)
    uv_bc = torch.cat([uv_top, uv_wall, uv_wall, uv_wall], dim=0).to(device=device, dtype=dtype)
    return xy_bc, uv_bc


def make_evaluation_grid(
    grid_size: int,
    length: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a uniform structured 2D grid over [0, length]^2.

    Returns (X, Y, xy_flat) where X, Y have shape (grid_size, grid_size) and
    xy_flat has shape (grid_size**2, 2).
    """
    axis = np.linspace(0.0, length, grid_size, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(axis, axis)
    xy_flat = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    return grid_x, grid_y, xy_flat
