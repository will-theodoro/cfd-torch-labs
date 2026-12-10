"""Scientific CFD visualization and ParaView VTK export utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules and "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.benchmarks.ghia1982 import GhiaComparisonResult


def plot_velocity_magnitude(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    save_path: str | Path,
    title: str = "Velocity Magnitude |u|",
) -> None:
    """Save a geometrically accurate velocity magnitude contour plot."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    speed = np.sqrt(u**2 + v**2)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    cf = ax.tricontourf(x, y, speed, levels=60, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="|u|")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_cfd_dashboard(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    p_grid: np.ndarray,
    vorticity_grid: np.ndarray,
    residual_grid: np.ndarray,
    save_path: str | Path,
    title: str = "2D Lid-Driven Cavity — CFD Diagnostics",
    vortex_center: tuple[float, float] | None = None,
) -> None:
    """Save a 2x2 publication-grade CFD diagnostic dashboard.

    Panels:
      (1) Velocity magnitude |u| + streamlines (+ vortex core marker)
      (2) Pressure field p(x, y)
      (3) Vorticity omega(x, y) (robustly clipped to avoid corner singularity washout)
      (4) Spatial PDE residual log10(||r||_2)
    """
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    speed = np.sqrt(u_grid**2 + v_grid**2)
    log_res = np.log10(np.maximum(residual_grid, 1e-12))

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 10.5))

    # 1. Velocity magnitude + streamlines
    ax = axes[0, 0]
    cf0 = ax.contourf(grid_x, grid_y, speed, levels=60, cmap="viridis")
    ax.streamplot(
        grid_x,
        grid_y,
        u_grid,
        v_grid,
        color="white",
        linewidth=0.8,
        density=1.4,
        arrowsize=0.9,
    )
    if vortex_center is not None:
        ax.plot(
            vortex_center[0],
            vortex_center[1],
            marker="x",
            color="#ff5252",
            markersize=8,
            markeredgewidth=2.0,
            label=f"Vortex ({vortex_center[0]:.3f}, {vortex_center[1]:.3f})",
        )
        ax.legend(loc="lower right", fontsize=8, framealpha=0.85)
    fig.colorbar(cf0, ax=ax, fraction=0.046, pad=0.04, label="|u|")
    ax.set_xlim(float(grid_x.min()), float(grid_x.max()))
    ax.set_ylim(float(grid_y.min()), float(grid_y.max()))
    ax.set_title("Velocity Magnitude & Streamlines")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")

    # 2. Pressure field (robust bounds to ignore top-corner pressure spikes)
    ax = axes[0, 1]
    p_lo, p_hi = np.percentile(p_grid, [2.0, 98.0])
    p_lim = max(abs(p_lo), abs(p_hi), 1e-6)
    cf1 = ax.contourf(
        grid_x,
        grid_y,
        np.clip(p_grid, -p_lim, p_lim),
        levels=60,
        cmap="RdBu_r",
    )
    fig.colorbar(cf1, ax=ax, fraction=0.046, pad=0.04, label="p (clipped 2–98%)")
    ax.set_title("Pressure Field p(x, y)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")

    # 3. Vorticity field
    ax = axes[1, 0]
    w_lim = max(float(np.percentile(np.abs(vorticity_grid), 97.0)), 1e-6)
    cf2 = ax.contourf(
        grid_x,
        grid_y,
        np.clip(vorticity_grid, -w_lim, w_lim),
        levels=60,
        cmap="coolwarm",
    )
    fig.colorbar(cf2, ax=ax, fraction=0.046, pad=0.04, label="ω = ∂v/∂x − ∂u/∂y")
    ax.set_title("Vorticity Field ω(x, y)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")

    # 4. Log10 PDE residual magnitude
    ax = axes[1, 1]
    cf3 = ax.contourf(grid_x, grid_y, log_res, levels=60, cmap="magma")
    fig.colorbar(cf3, ax=ax, fraction=0.046, pad=0.04, label="log10(||r_PDE||₂)")
    ax.set_title("Spatial PDE Residual Map")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_ghia_comparison(
    comparison: GhiaComparisonResult,
    save_path: str | Path,
) -> None:
    """Plot PINN centerline profiles against Ghia, Ghia & Shin (1982) reference data."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # u(0.5, y) vs y
    ax = axes[0]
    ax.plot(comparison.u_pred_dense, comparison.y_dense, color="#1f77b4", lw=2.0, label="PINN")
    ax.scatter(
        comparison.u_ref,
        comparison.y_ref,
        color="#d62728",
        s=36,
        zorder=5,
        label="Ghia et al. (1982)",
    )
    ax.axvline(0.0, color="gray", lw=0.7, ls="--")
    ax.set_xlabel("u(0.5, y) / U_lid")
    ax.set_ylabel("y / L")
    ax.set_title(f"Vertical Centerline (Rel. L2 = {comparison.u_rel_l2:.2%})")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # v(x, 0.5) vs x
    ax = axes[1]
    ax.plot(comparison.x_dense, comparison.v_pred_dense, color="#1f77b4", lw=2.0, label="PINN")
    ax.scatter(
        comparison.x_ref,
        comparison.v_ref,
        color="#d62728",
        s=36,
        zorder=5,
        label="Ghia et al. (1982)",
    )
    ax.axhline(0.0, color="gray", lw=0.7, ls="--")
    ax.set_xlabel("x / L")
    ax.set_ylabel("v(x, 0.5) / U_lid")
    ax.set_title(f"Horizontal Centerline (Rel. L2 = {comparison.v_rel_l2:.2%})")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.suptitle(
        f"Validation vs. Ghia, Ghia & Shin (1982) — Re = {comparison.reynolds}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_training_history(
    history: list[dict[str, float | int | str]],
    save_path: str | Path,
) -> None:
    """Plot semi-log training loss curves across Adam and L-BFGS stages."""
    if not history:
        return

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    steps = np.arange(1, len(history) + 1)
    total = np.array([float(row["total"]) for row in history])
    pde_cont = np.array([float(row["pde_cont"]) for row in history])
    pde_mom = np.array([float(row["pde_mom"]) for row in history])
    bc = np.array([float(row["bc"]) for row in history])
    pressure = np.array([float(row["pressure"]) for row in history])

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.semilogy(steps, np.maximum(total, 1e-16), label="Total", lw=2.0, color="#111111")
    ax.semilogy(steps, np.maximum(pde_mom, 1e-16), label="PDE Momentum", lw=1.4)
    if np.any(pde_cont > 0):
        ax.semilogy(steps, np.maximum(pde_cont, 1e-16), label="PDE Continuity", lw=1.4)
    ax.semilogy(steps, np.maximum(bc, 1e-16), label="Boundary (BC)", lw=1.4)
    ax.semilogy(steps, np.maximum(pressure, 1e-16), label="Pressure Gauge", lw=1.1, alpha=0.8)

    # Mark Adam -> L-BFGS transition if present
    stages = [str(row.get("stage", "adam")) for row in history]
    if "lbfgs" in stages and "adam" in stages:
        transition = stages.index("lbfgs") + 1
        ax.axvline(
            transition,
            color="#d62728",
            ls="--",
            lw=1.3,
            label="Adam → L-BFGS",
        )

    ax.set_xlabel("Optimization Step (Logged)")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title("PINN Training Convergence")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def export_vtk_structured_points(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    scalars: dict[str, np.ndarray],
    save_path: str | Path,
) -> None:
    """Export 2D structured grid fields to legacy ASCII VTK format for ParaView."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ny, nx = grid_x.shape
    dx = float(grid_x[0, 1] - grid_x[0, 0]) if nx > 1 else 1.0
    dy = float(grid_y[1, 0] - grid_y[0, 0]) if ny > 1 else 1.0
    ox = float(grid_x[0, 0])
    oy = float(grid_y[0, 0])
    n_pts = nx * ny

    lines: list[str] = [
        "# vtk DataFile Version 3.0",
        "cfd-torch-labs 2D flow field",
        "ASCII",
        "DATASET STRUCTURED_POINTS",
        f"DIMENSIONS {nx} {ny} 1",
        f"ORIGIN {ox:.8g} {oy:.8g} 0.0",
        f"SPACING {dx:.8g} {dy:.8g} 1.0",
        f"POINT_DATA {n_pts}",
        "VECTORS velocity float",
    ]

    u_flat = u_grid.ravel()
    v_flat = v_grid.ravel()
    lines.extend(f"{u_flat[i]:.7e} {v_flat[i]:.7e} 0.0" for i in range(n_pts))

    for name, arr in scalars.items():
        lines.append(f"SCALARS {name} float 1")
        lines.append("LOOKUP_TABLE default")
        flat = arr.ravel()
        lines.extend(f"{flat[i]:.7e}" for i in range(n_pts))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
