"""Compatibility re-export for ``src.data.pinn_sampler`` (canonical location)."""

from src.data.pinn_sampler import (
    make_evaluation_grid,
    sample_boundary_points,
    sample_collocation_points,
)

__all__ = [
    "make_evaluation_grid",
    "sample_boundary_points",
    "sample_collocation_points",
]
