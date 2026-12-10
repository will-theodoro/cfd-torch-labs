"""Scientific visualizations for TBNN turbulence closures (barycentric map, parity, duct sections)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules and "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.physics.turbulence.realizability import barycentric_triangle_xy

_SQRT3_OVER_2 = math.sqrt(3.0) / 2.0


def _extract_yz_grids(coords: np.ndarray, grid_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Extract 2D cross-section ``(yy, zz)`` grids from 2D ``(y, z)`` or 3D ``(x, y, z)`` coords."""
    ny, nz = grid_shape
    if coords.shape[1] >= 3:
        yy = coords[:, 1].reshape(ny, nz)
        zz = coords[:, 2].reshape(ny, nz)
    else:
        yy = coords[:, 0].reshape(ny, nz)
        zz = coords[:, 1].reshape(ny, nz)
    return yy, zz


def plot_uq_reliability_diagram(
    reliability_curve: dict[str, list[float]],
    calibration_ece: float,
    save_path: str | Path,
    title: str = "5-DoF Predictive Uncertainty Reliability Diagram",
) -> None:
    """Plot publication-grade 5-DoF reliability diagram (nominal vs empirical coverage + ECE)."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    nominal = np.asarray(reliability_curve["nominal"], dtype=np.float64)
    empirical = np.asarray(reliability_curve["empirical"], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0.0, 1.0], [0.0, 1.0], "k--", lw=1.3, label="Ideal Calibration")
    ax.fill_between(
        nominal,
        nominal,
        empirical,
        color="#1f77b4",
        alpha=0.18,
        label=f"Calibration Gap (ECE = {calibration_ece:.3f})",
    )
    ax.plot(
        nominal,
        empirical,
        "o-",
        color="#1f77b4",
        lw=2.2,
        markersize=6.5,
        label="TBNN-UQ (5-DoF)",
    )
    for nom, emp in zip(nominal, empirical, strict=True):
        ax.annotate(
            f"{emp:.1%}",
            (nom, emp),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
        )
    ax.set_xlabel("Nominal Gaussian Coverage", fontsize=10.5)
    ax.set_ylabel("Empirical Coverage (5 Independent DoF)", fontsize=10.5)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlim(0.42, 1.02)
    ax.set_ylim(0.42, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_barycentric_map(
    b_ref: torch.Tensor,
    b_pred: torch.Tensor,
    save_path: str | Path,
    b_boussinesq: torch.Tensor | None = None,
    max_points: int = 3000,
    title: str = "Lumley / Banerjee Barycentric Anisotropy Map",
) -> None:
    """Plot anisotropy states inside the equilateral barycentric realizability triangle."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = b_ref.shape[0]
    idx = torch.linspace(0, n - 1, max_points).long() if n > max_points else torch.arange(n)

    xy_ref = barycentric_triangle_xy(b_ref[idx]).detach().cpu().numpy()
    xy_pred = barycentric_triangle_xy(b_pred[idx]).detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(6.8, 6.0))
    # Draw realizability triangle boundary
    tri_x = [0.0, 1.0, 0.5, 0.0]
    tri_y = [0.0, 0.0, _SQRT3_OVER_2, 0.0]
    ax.plot(tri_x, tri_y, color="#222222", lw=2.0, zorder=10)

    if b_boussinesq is not None:
        xy_bous = barycentric_triangle_xy(b_boussinesq[idx]).detach().cpu().numpy()
        ax.scatter(
            xy_bous[:, 0],
            xy_bous[:, 1],
            s=8,
            alpha=0.25,
            color="#7f7f7f",
            label="Boussinesq",
            zorder=2,
        )

    ax.scatter(
        xy_ref[:, 0],
        xy_ref[:, 1],
        s=10,
        alpha=0.45,
        color="#1f77b4",
        label="DNS / Reference",
        zorder=3,
    )
    ax.scatter(
        xy_pred[:, 0],
        xy_pred[:, 1],
        s=10,
        alpha=0.45,
        color="#d62728",
        label="TBNN Prediction",
        zorder=4,
    )

    ax.text(-0.04, -0.04, "2C\n(Two-Component)", ha="center", va="top", fontsize=9)
    ax.text(1.04, -0.04, "1C\n(One-Component)", ha="center", va="top", fontsize=9)
    ax.text(0.5, _SQRT3_OVER_2 + 0.03, "3C (Isotropic)", ha="center", va="bottom", fontsize=9)

    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.14, _SQRT3_OVER_2 + 0.12)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_anisotropy_parity(
    b_ref: torch.Tensor,
    b_pred: torch.Tensor,
    save_path: str | Path,
    b_boussinesq: torch.Tensor | None = None,
    max_points: int = 3000,
    title: str = "Reynolds Stress Anisotropy Parity (b_ij)",
) -> None:
    """Plot 2x3 parity comparison for all 6 independent symmetric components of b_ij."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = b_ref.shape[0]
    idx = np.linspace(0, n - 1, min(n, max_points), dtype=int)
    ref_np = b_ref.detach().cpu().numpy()[idx]
    pred_np = b_pred.detach().cpu().numpy()[idx]
    bous_np = b_boussinesq.detach().cpu().numpy()[idx] if b_boussinesq is not None else None

    comps = [
        ("b₁₁", 0, 0),
        ("b₂₂", 1, 1),
        ("b₃₃", 2, 2),
        ("b₁₂", 0, 1),
        ("b₁₃", 0, 2),
        ("b₂₃", 1, 2),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.8))
    for ax, (label, i, j) in zip(axes.ravel(), comps, strict=True):
        y_t = ref_np[:, i, j]
        y_p = pred_np[:, i, j]
        lo = float(min(y_t.min(), y_p.min()))
        hi = float(max(y_t.max(), y_p.max()))
        pad = 0.08 * max(hi - lo, 0.05)

        if bous_np is not None:
            ax.scatter(y_t, bous_np[:, i, j], s=6, alpha=0.22, color="#8c8c8c", label="Boussinesq")
        ax.scatter(y_t, y_p, s=7, alpha=0.45, color="#1f77b4", label="TBNN")
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.0)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(label)
        ax.set_xlabel("Reference")
        ax.set_ylabel("Predicted")
        ax.grid(True, alpha=0.25)

    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_duct_normal_anisotropy_section(
    coords: np.ndarray,
    grid_shape: tuple[int, int],
    b_ref: torch.Tensor,
    b_pred: torch.Tensor,
    b_boussinesq: torch.Tensor,
    save_path: str | Path,
    title: str = "Square Duct Cross-Section: Normal-Stress Anisotropy (b₂₂ − b₃₃)",
) -> None:
    """Plot 1x4 spatial comparison of b_22 - b_33 (Prandtl secondary-flow driver)."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ny, nz = grid_shape
    yy, zz = _extract_yz_grids(coords, grid_shape)

    def _nd(t: torch.Tensor) -> np.ndarray:
        arr = t.detach().cpu().numpy().reshape(ny, nz, 3, 3)
        return arr[:, :, 1, 1] - arr[:, :, 2, 2]

    nd_ref = _nd(b_ref)
    nd_bous = _nd(b_boussinesq)
    nd_pred = _nd(b_pred)
    nd_err = np.abs(nd_pred - nd_ref)

    vmax = max(float(np.max(np.abs(nd_ref))), 1e-4)

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.1))
    panels = [
        (nd_ref, "Reference (DNS)", "RdBu_r", -vmax, vmax),
        (nd_bous, "Boussinesq Baseline", "RdBu_r", -vmax, vmax),
        (nd_pred, "TBNN Prediction", "RdBu_r", -vmax, vmax),
        (nd_err, "|TBNN − Reference|", "magma", 0.0, max(float(np.max(nd_err)), 1e-4)),
    ]

    for ax, (field, subtitle, cmap, lo, hi) in zip(axes, panels, strict=True):
        levels = np.linspace(lo, hi, 45)
        cf = ax.contourf(yy, zz, np.clip(field, lo, hi), levels=levels, cmap=cmap)
        fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(subtitle)
        ax.set_xlabel("y / h")
        ax.set_ylabel("z / h")

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_tbnn_history(history: list[dict[str, Any]], save_path: str | Path) -> None:
    """Plot train/validation loss and realizability penalty convergence."""
    if not history:
        return
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = np.array([int(row["epoch"]) for row in history])
    train_loss = np.array([float(row["train_loss"]) for row in history])
    val_loss = np.array([float(row["val_loss"]) for row in history])
    val_real = np.array([float(row["val_realizability_violation"]) for row in history])

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    ax = axes[0]
    ax.semilogy(epochs, np.maximum(train_loss, 1e-16), label="Train Loss", lw=1.8)
    ax.semilogy(epochs, np.maximum(val_loss, 1e-16), label="Val Loss (Leave-Re-Out)", lw=1.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title("TBNN Convergence")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()

    ax2 = axes[1]
    ax2.plot(epochs, val_real * 100.0, color="#d62728", lw=1.8)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Unrealizable Points (%)")
    ax2.set_title("Validation Realizability Violation Rate")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_uq_diagnostics(
    b_ref: torch.Tensor,
    b_mean: torch.Tensor,
    total_std: torch.Tensor,
    epistemic_std: torch.Tensor,
    save_path: str | Path,
    coords: np.ndarray | None = None,
    grid_shape: tuple[int, int] | None = None,
    title: str = "TBNN Uncertainty Quantification & Calibration",
) -> None:
    """Plot spatial error vs predictive std (when gridded) and Gaussian calibration curve."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    err = np.abs((b_mean - b_ref).detach().cpu().numpy())
    std_tot = np.maximum(total_std.detach().cpu().numpy(), 1e-8)
    std_epi = epistemic_std.detach().cpu().numpy()

    # Empirical calibration curve on the 5 independent components of traceless symmetric b
    ind_rows = (0, 1, 0, 0, 1)
    ind_cols = (0, 1, 1, 2, 2)
    nominal = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.6827, 0.8, 0.9, 0.95, 0.99])
    z_quantiles = np.array([0.1257, 0.2533, 0.3853, 0.5244, 0.6745, 0.8416, 1.0, 1.2816, 1.6449, 1.96, 2.5758])
    z_vals = err[..., ind_rows, ind_cols] / std_tot[..., ind_rows, ind_cols]
    empirical = np.array([float(np.mean(z_vals <= zq)) for zq in z_quantiles])
    ece_idx = [4, 6, 7, 8, 9]
    ece_val = float(np.mean(np.abs(empirical[ece_idx] - nominal[ece_idx])))

    has_grid = coords is not None and grid_shape is not None and grid_shape[0] * grid_shape[1] == err.shape[0]

    if has_grid:
        assert coords is not None and grid_shape is not None
        ny, nz = grid_shape
        yy, zz = _extract_yz_grids(coords, grid_shape)
        cell_err = np.sqrt(np.sum(err**2, axis=(-2, -1))).reshape(ny, nz)
        cell_std = np.sqrt(np.sum(std_tot**2, axis=(-2, -1))).reshape(ny, nz)
        cell_epi = np.sqrt(np.sum(std_epi**2, axis=(-2, -1))).reshape(ny, nz)

        fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2))
        for ax, field, sub, cmap in (
            (axes[0], cell_err, "Frobenius Error ||b̂ − b_ref||_F", "magma"),
            (axes[1], cell_std, "Total Predictive Std σ_tot", "viridis"),
            (axes[2], cell_epi, "Epistemic Std σ_epi (Ensemble)", "plasma"),
        ):
            cf = ax.contourf(yy, zz, field, levels=40, cmap=cmap)
            fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(sub, fontsize=10)
            ax.set_xlabel("y / h")
            ax.set_ylabel("z / h")

        ax_cal = axes[3]
    else:
        fig, ax_cal = plt.subplots(figsize=(5.5, 5.0))

    ax_cal.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal Calibration")
    ax_cal.fill_between(
        nominal, nominal, empirical, color="#1f77b4", alpha=0.16, label=f"Gap (ECE={ece_val:.3f})"
    )
    ax_cal.plot(nominal, empirical, "o-", color="#1f77b4", lw=2.0, markersize=5, label="TBNN-UQ (5-DoF)")
    ax_cal.set_xlabel("Nominal Gaussian Coverage")
    ax_cal.set_ylabel("Empirical Coverage (5-DoF)")
    ax_cal.set_title("5-DoF Reliability Diagram", fontsize=10)
    ax_cal.set_xlim(0.0, 1.0)
    ax_cal.set_ylim(0.0, 1.02)
    ax_cal.grid(True, alpha=0.3)
    ax_cal.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_aposteriori_secondary_flow(
    coords: np.ndarray,
    grid_shape: tuple[int, int],
    solutions: dict[str, Any],
    save_path: str | Path,
    title: str = "A Posteriori Square-Duct Secondary Flow (Prandtl 8 Corner Vortices)",
    dns_v_mean: np.ndarray | None = None,
    dns_w_mean: np.ndarray | None = None,
) -> None:
    """Plot a posteriori secondary velocity magnitude + streamlines/quivers (uniform or stretched)."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ny, nz = grid_shape
    yy, zz = _extract_yz_grids(coords, grid_shape)

    sol_ref = solutions["ref"]
    sol_bous = solutions["boussinesq"]
    sol_tbnn = solutions["tbnn"]

    speed_ref = np.hypot(sol_ref.v_mean, sol_ref.w_mean)
    speed_bous = np.hypot(sol_bous.v_mean, sol_bous.w_mean)
    speed_tbnn = np.hypot(sol_tbnn.v_mean, sol_tbnn.w_mean)

    panels: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
    if dns_v_mean is not None and dns_w_mean is not None:
        speed_dns = np.hypot(dns_v_mean, dns_w_mean)
        panels.append((dns_v_mean, dns_w_mean, speed_dns, f"Real DNS u_ref (max={speed_dns.max():.4f})"))
    panels.extend(
        [
            (sol_ref.v_mean, sol_ref.w_mean, speed_ref, f"DNS-b_ref Driven (max={speed_ref.max():.4f})"),
            (sol_bous.v_mean, sol_bous.w_mean, speed_bous, f"Boussinesq (max={speed_bous.max():.4f})"),
            (sol_tbnn.v_mean, sol_tbnn.w_mean, speed_tbnn, f"TBNN-Driven (max={speed_tbnn.max():.4f})"),
        ]
    )

    vmax = max(max(float(p[2].max()) for p in panels), 1e-6)
    levels = np.linspace(0.0, vmax, 45)

    y_axis = yy[:, 0]
    z_axis = zz[0, :]
    dy_diffs = np.abs(np.diff(y_axis))
    dz_diffs = np.abs(np.diff(z_axis))
    is_uniform = (
        float(dy_diffs.max() / max(float(dy_diffs.min()), 1e-12)) < 1.05
        and float(dz_diffs.max() / max(float(dz_diffs.min()), 1e-12)) < 1.05
    )
    z_grid_t, y_grid_t = np.meshgrid(y_axis, z_axis)  # shape (nz, ny)

    fig, axes = plt.subplots(1, len(panels), figsize=(4.9 * len(panels), 4.7))
    for ax, (v_fld, w_fld, speed, sub) in zip(axes, panels, strict=True):
        cf = ax.contourf(z_grid_t, y_grid_t, np.clip(speed.T, 0.0, vmax), levels=levels, cmap="viridis")
        if speed.max() > 1e-8:
            if is_uniform:
                ax.streamplot(
                    y_axis,
                    z_axis,
                    v_fld.T,
                    w_fld.T,
                    color="white",
                    linewidth=0.8,
                    density=1.35,
                    arrowsize=0.8,
                )
            else:
                step = max(ny // 18, 1)
                ax.quiver(
                    z_grid_t[::step, ::step],
                    y_grid_t[::step, ::step],
                    v_fld.T[::step, ::step],
                    w_fld.T[::step, ::step],
                    color="white",
                    alpha=0.85,
                    scale_units="xy",
                )
        fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04, label="√(V² + W²)")
        ax.set_xlim(float(y_axis.min()), float(y_axis.max()))
        ax.set_ylim(float(z_axis.min()), float(z_axis.max()))
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(sub, fontsize=10.2)
        ax.set_xlabel("y / h")
        ax.set_ylabel("z / h")

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
