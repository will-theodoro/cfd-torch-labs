"""Scientific visualizations for TBNN turbulence closures (barycentric map, parity, duct sections)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.physics.turbulence.realizability import barycentric_triangle_xy

_SQRT3_OVER_2 = math.sqrt(3.0) / 2.0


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
    yy = coords[:, 0].reshape(ny, nz)
    zz = coords[:, 1].reshape(ny, nz)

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
