"""Ghia, Ghia & Shin (1982) lid-driven cavity benchmark data and evaluation metrics.

Reference:
    U. Ghia, K. N. Ghia, and C. T. Shin, "High-Re Solutions for Incompressible Flow
    Using the Navier-Stokes Equations and a Multigrid Method", Journal of Computational
    Physics, Vol. 48, No. 3, pp. 387-411, 1982.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from src.physics.navier_stokes import predict_velocity_pressure


@dataclass(frozen=True)
class GhiaReference:
    """Centerline velocity profiles and primary vortex properties from Ghia et al. (1982)."""

    reynolds: int
    y_coords: np.ndarray
    u_centerline: np.ndarray
    x_coords: np.ndarray
    v_centerline: np.ndarray
    primary_vortex_center: tuple[float, float]
    primary_vortex_psi_min: float


@dataclass
class GhiaComparisonResult:
    """Quantitative error metrics and profiles comparing a PINN against Ghia et al. (1982)."""

    reynolds: int
    y_ref: np.ndarray
    u_ref: np.ndarray
    u_pred_at_ref: np.ndarray
    y_dense: np.ndarray
    u_pred_dense: np.ndarray
    x_ref: np.ndarray
    v_ref: np.ndarray
    v_pred_at_ref: np.ndarray
    x_dense: np.ndarray
    v_pred_dense: np.ndarray
    u_rel_l2: float
    v_rel_l2: float
    u_linf: float
    v_linf: float
    u_mae: float
    v_mae: float

    def summary_dict(self) -> dict[str, float | int]:
        """Return scalar error metrics suitable for JSON logging."""
        return {
            "reynolds": self.reynolds,
            "u_rel_l2": float(self.u_rel_l2),
            "v_rel_l2": float(self.v_rel_l2),
            "u_linf": float(self.u_linf),
            "v_linf": float(self.v_linf),
            "u_mae": float(self.u_mae),
            "v_mae": float(self.v_mae),
        }


# Table I y-coordinates (129x129 uniform grid stations)
_GHIA_Y = np.array(
    [
        0.0000,
        0.0547,
        0.0625,
        0.0703,
        0.1016,
        0.1719,
        0.2813,
        0.4531,
        0.5000,
        0.6172,
        0.7344,
        0.8516,
        0.9531,
        0.9609,
        0.9688,
        0.9766,
        1.0000,
    ],
    dtype=np.float64,
)

# Table II x-coordinates (129x129 uniform grid stations)
_GHIA_X = np.array(
    [
        0.0000,
        0.0625,
        0.0703,
        0.0781,
        0.0938,
        0.1563,
        0.2266,
        0.2344,
        0.5000,
        0.8047,
        0.8594,
        0.9063,
        0.9453,
        0.9531,
        0.9609,
        0.9688,
        1.0000,
    ],
    dtype=np.float64,
)

GHIA_REFERENCES: dict[int, GhiaReference] = {
    100: GhiaReference(
        reynolds=100,
        y_coords=_GHIA_Y,
        u_centerline=np.array(
            [
                0.00000,
                -0.03717,
                -0.04192,
                -0.04775,
                -0.06434,
                -0.10150,
                -0.15662,
                -0.21090,
                -0.20581,
                -0.13641,
                0.00332,
                0.23151,
                0.68717,
                0.73722,
                0.78871,
                0.84123,
                1.00000,
            ],
            dtype=np.float64,
        ),
        x_coords=_GHIA_X,
        v_centerline=np.array(
            [
                0.00000,
                0.09233,
                0.10091,
                0.10890,
                0.12317,
                0.16077,
                0.17507,
                0.17527,
                0.05454,
                -0.24533,
                -0.22445,
                -0.16914,
                -0.10313,
                -0.08864,
                -0.07391,
                -0.05906,
                0.00000,
            ],
            dtype=np.float64,
        ),
        primary_vortex_center=(0.6172, 0.7344),
        primary_vortex_psi_min=-0.103423,
    ),
    400: GhiaReference(
        reynolds=400,
        y_coords=_GHIA_Y,
        u_centerline=np.array(
            [
                0.00000,
                -0.08186,
                -0.09266,
                -0.10338,
                -0.14612,
                -0.24299,
                -0.32726,
                -0.17119,
                -0.11477,
                0.02135,
                0.16256,
                0.29093,
                0.55892,
                0.61756,
                0.68439,
                0.75837,
                1.00000,
            ],
            dtype=np.float64,
        ),
        x_coords=_GHIA_X,
        # Note: v at x=0.9063 (-0.23827) is reproduced verbatim from Ghia et al. (1982) Table II;
        # the CFD literature notes this single entry is a printing anomaly in the original paper.
        v_centerline=np.array(
            [
                0.00000,
                0.18360,
                0.19713,
                0.20920,
                0.22965,
                0.28124,
                0.30203,
                0.30174,
                0.05186,
                -0.38598,
                -0.44993,
                -0.23827,
                -0.22847,
                -0.19254,
                -0.15663,
                -0.12146,
                0.00000,
            ],
            dtype=np.float64,
        ),
        primary_vortex_center=(0.5547, 0.6055),
        primary_vortex_psi_min=-0.113909,
    ),
    1000: GhiaReference(
        reynolds=1000,
        y_coords=_GHIA_Y,
        u_centerline=np.array(
            [
                0.00000,
                -0.18109,
                -0.20196,
                -0.22220,
                -0.29730,
                -0.38289,
                -0.27805,
                -0.10648,
                -0.06080,
                0.05702,
                0.18719,
                0.33304,
                0.46604,
                0.51117,
                0.57492,
                0.65928,
                1.00000,
            ],
            dtype=np.float64,
        ),
        x_coords=_GHIA_X,
        v_centerline=np.array(
            [
                0.00000,
                0.27485,
                0.29012,
                0.30353,
                0.32627,
                0.37095,
                0.33075,
                0.32235,
                0.02526,
                -0.31966,
                -0.42665,
                -0.51550,
                -0.39188,
                -0.33714,
                -0.27669,
                -0.21388,
                0.00000,
            ],
            dtype=np.float64,
        ),
        primary_vortex_center=(0.5313, 0.5625),
        primary_vortex_psi_min=-0.117929,
    ),
}


def get_ghia_reference(reynolds: float) -> GhiaReference | None:
    """Return Ghia et al. (1982) reference data if available for the given Reynolds number."""
    re_int = round(reynolds)
    if abs(reynolds - re_int) < 1e-6 and re_int in GHIA_REFERENCES:
        return GHIA_REFERENCES[re_int]
    return None


def _relative_l2(pred: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref))
    if denom == 0.0:
        return float(np.linalg.norm(pred - ref))
    return float(np.linalg.norm(pred - ref) / denom)


def _eval_uv(
    model: nn.Module,
    xy_np: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
    formulation: str,
) -> tuple[np.ndarray, np.ndarray]:
    xy_t = torch.tensor(xy_np, device=device, dtype=dtype)
    if formulation == "primitive":
        with torch.no_grad():
            u_t, v_t, _ = predict_velocity_pressure(model, xy_t, formulation=formulation)
    else:
        u_t, v_t, _ = predict_velocity_pressure(
            model, xy_t, formulation=formulation, create_graph=False
        )
    return u_t.detach().cpu().numpy().ravel(), v_t.detach().cpu().numpy().ravel()


def evaluate_against_ghia(
    model: nn.Module,
    reynolds: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    formulation: str = "primitive",
    length: float = 1.0,
    u_lid: float = 1.0,
    n_dense: int = 201,
) -> GhiaComparisonResult | None:
    """Evaluate a trained PINN along both centerlines against Ghia et al. (1982)."""
    ref = get_ghia_reference(reynolds)
    if ref is None:
        return None

    model.eval()

    # Vertical centerline x = 0.5 * L
    xy_vert_ref = np.column_stack([np.full_like(ref.y_coords, 0.5 * length), ref.y_coords * length])
    u_pred_ref, _ = _eval_uv(model, xy_vert_ref, device, dtype, formulation)
    u_pred_ref = u_pred_ref / u_lid

    y_dense = np.linspace(0.0, 1.0, n_dense)
    xy_vert_dense = np.column_stack([np.full_like(y_dense, 0.5 * length), y_dense * length])
    u_pred_dense, _ = _eval_uv(model, xy_vert_dense, device, dtype, formulation)
    u_pred_dense = u_pred_dense / u_lid

    # Horizontal centerline y = 0.5 * L
    xy_horiz_ref = np.column_stack(
        [ref.x_coords * length, np.full_like(ref.x_coords, 0.5 * length)]
    )
    _, v_pred_ref = _eval_uv(model, xy_horiz_ref, device, dtype, formulation)
    v_pred_ref = v_pred_ref / u_lid

    x_dense = np.linspace(0.0, 1.0, n_dense)
    xy_horiz_dense = np.column_stack([x_dense * length, np.full_like(x_dense, 0.5 * length)])
    _, v_pred_dense = _eval_uv(model, xy_horiz_dense, device, dtype, formulation)
    v_pred_dense = v_pred_dense / u_lid

    return GhiaComparisonResult(
        reynolds=ref.reynolds,
        y_ref=ref.y_coords,
        u_ref=ref.u_centerline,
        u_pred_at_ref=u_pred_ref,
        y_dense=y_dense,
        u_pred_dense=u_pred_dense,
        x_ref=ref.x_coords,
        v_ref=ref.v_centerline,
        v_pred_at_ref=v_pred_ref,
        x_dense=x_dense,
        v_pred_dense=v_pred_dense,
        u_rel_l2=_relative_l2(u_pred_ref, ref.u_centerline),
        v_rel_l2=_relative_l2(v_pred_ref, ref.v_centerline),
        u_linf=float(np.max(np.abs(u_pred_ref - ref.u_centerline))),
        v_linf=float(np.max(np.abs(v_pred_ref - ref.v_centerline))),
        u_mae=float(np.mean(np.abs(u_pred_ref - ref.u_centerline))),
        v_mae=float(np.mean(np.abs(v_pred_ref - ref.v_centerline))),
    )


def compute_streamfunction_on_grid(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
) -> np.ndarray:
    """Reconstruct streamfunction psi on a regular grid with psi = 0 on walls.

    Integrates dpsi/dy = u from bottom (y=0) and dpsi/dx = -v from left (x=0)
    and averages both estimates for numerical symmetry.
    """
    dy = np.diff(grid_y, axis=0)
    psi_from_y = np.zeros_like(u_grid, dtype=np.float64)
    psi_from_y[1:, :] = np.cumsum(0.5 * (u_grid[:-1, :] + u_grid[1:, :]) * dy, axis=0)

    dx = np.diff(grid_x, axis=1)
    psi_from_x = np.zeros_like(v_grid, dtype=np.float64)
    psi_from_x[:, 1:] = -np.cumsum(0.5 * (v_grid[:, :-1] + v_grid[:, 1:]) * dx, axis=1)

    return 0.5 * (psi_from_y + psi_from_x)


def locate_primary_vortex(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
) -> dict[str, float]:
    """Estimate primary clockwise vortex center (x_c, y_c) and minimum streamfunction psi_min."""
    psi = compute_streamfunction_on_grid(grid_x, grid_y, u_grid, v_grid)
    # Exclude boundary rows/cols
    interior = psi[1:-1, 1:-1]
    iy, ix = np.unravel_index(int(np.argmin(interior)), interior.shape)
    iy += 1
    ix += 1
    return {
        "x_center": float(grid_x[iy, ix]),
        "y_center": float(grid_y[iy, ix]),
        "psi_min": float(psi[iy, ix]),
    }
