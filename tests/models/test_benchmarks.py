"""Tests for Ghia (1982) benchmark data, vortex detection, and config validation."""

from __future__ import annotations

import numpy as np
import pytest

from src.benchmarks.ghia1982 import (
    GHIA_REFERENCES,
    get_ghia_reference,
    locate_primary_vortex,
)
from src.data.pinn_sampler import make_evaluation_grid
from src.pipelines.pinn_config import config_from_dict


@pytest.mark.parametrize("re", [100, 400, 1000])
def test_ghia_reference_tables_integrity(re: int) -> None:
    ref = get_ghia_reference(float(re))
    assert ref is not None
    assert len(ref.y_coords) == 17
    assert len(ref.u_centerline) == 17
    assert len(ref.x_coords) == 17
    assert len(ref.v_centerline) == 17
    assert ref.u_centerline[0] == 0.0
    assert ref.u_centerline[-1] == 1.0
    assert ref.v_centerline[0] == 0.0
    assert ref.v_centerline[-1] == 0.0
    assert re in GHIA_REFERENCES


def test_locate_primary_vortex_synthetic_streamfunction() -> None:
    """For psi(x, y) = -sin(pi*x)*sin(pi*y), minimum is -1 at (0.5, 0.5)."""
    gx, gy, _ = make_evaluation_grid(101, length=1.0)
    u = -np.pi * np.sin(np.pi * gx) * np.cos(np.pi * gy)
    v = np.pi * np.cos(np.pi * gx) * np.sin(np.pi * gy)

    vortex = locate_primary_vortex(gx, gy, u, v)
    assert abs(vortex["x_center"] - 0.5) < 0.02
    assert abs(vortex["y_center"] - 0.5) < 0.02
    assert abs(vortex["psi_min"] - (-1.0)) < 0.01


def test_config_rejects_inconsistent_physics_and_out_dim() -> None:
    with pytest.raises(ValueError, match="Inconsistent physical parameters"):
        config_from_dict({"physics": {"reynolds": 100.0, "nu": 0.05}})

    with pytest.raises(ValueError, match="incompatible"):
        config_from_dict(
            {
                "physics": {"reynolds": 100.0, "formulation": "streamfunction"},
                "model": {"out_dim": 3},
            }
        )
