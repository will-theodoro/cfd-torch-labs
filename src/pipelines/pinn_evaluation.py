"""Reusable CFD post-processing, physical diagnostics, and benchmark evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.benchmarks.ghia1982 import (
    evaluate_against_ghia,
    get_ghia_reference,
    locate_primary_vortex,
)
from src.data.pinn_sampler import make_evaluation_grid, sample_boundary_points
from src.models.pinn import build_model
from src.physics.navier_stokes import compute_navier_stokes_2d, predict_velocity_pressure
from src.pipelines.pinn_config import ExperimentConfig, config_from_dict, load_config
from src.utils.reproducibility import resolve_device, resolve_dtype
from src.utils.visualization import (
    export_vtk_structured_points,
    plot_cfd_dashboard,
    plot_ghia_comparison,
    plot_training_history,
    plot_velocity_magnitude,
)


def _evaluate_grid_chunked(
    model: nn.Module,
    xy_flat: np.ndarray,
    nu: float,
    rho: float,
    formulation: str,
    device: torch.device,
    dtype: torch.dtype,
    chunk_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Evaluate fields, vorticity, and PDE residuals in memory-safe batches."""
    model.eval()
    keys = ("u", "v", "p", "r_cont", "r_mom_x", "r_mom_y", "vorticity")
    buffers: dict[str, list[np.ndarray]] = {k: [] for k in keys}

    n_total = xy_flat.shape[0]
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        xy_chunk = torch.tensor(xy_flat[start:end], device=device, dtype=dtype)
        state = compute_navier_stokes_2d(
            model,
            xy_chunk,
            nu=nu,
            rho=rho,
            formulation=formulation,
        )
        for key, tensor in zip(keys, state, strict=True):
            buffers[key].append(tensor.detach().cpu().numpy().ravel())

    return {k: np.concatenate(v, axis=0) for k, v in buffers.items()}


def evaluate_experiment(
    model: nn.Module,
    cfg: ExperimentConfig,
    run_dir: str | Path,
    device: torch.device,
    dtype: torch.dtype,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run full physical validation, export fields, and generate diagnostic figures."""
    out_dir = Path(run_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    assert cfg.physics.nu is not None
    grid_size = cfg.evaluation.grid_size
    grid_x, grid_y, xy_flat = make_evaluation_grid(grid_size, length=cfg.physics.length)

    flat_fields = _evaluate_grid_chunked(
        model=model,
        xy_flat=xy_flat,
        nu=cfg.physics.nu,
        rho=cfg.physics.rho,
        formulation=cfg.physics.formulation,
        device=device,
        dtype=dtype,
    )

    shape = (grid_size, grid_size)
    u_grid = flat_fields["u"].reshape(shape)
    v_grid = flat_fields["v"].reshape(shape)
    p_grid = flat_fields["p"].reshape(shape)
    r_cont_grid = flat_fields["r_cont"].reshape(shape)
    r_mom_x_grid = flat_fields["r_mom_x"].reshape(shape)
    r_mom_y_grid = flat_fields["r_mom_y"].reshape(shape)
    vorticity_grid = flat_fields["vorticity"].reshape(shape)
    residual_grid = np.sqrt(r_cont_grid**2 + r_mom_x_grid**2 + r_mom_y_grid**2)

    # Evaluate boundary error on an independent validation boundary sample
    xy_bc_val, uv_bc_val = sample_boundary_points(
        n_per_edge=max(cfg.sampling.n_boundary_per_edge, 256),
        device=device,
        method="sobol",
        u_lid=cfg.physics.u_lid,
        length=cfg.physics.length,
        corner_eps=cfg.sampling.corner_eps,
        seed=cfg.seed + 9999,
        dtype=dtype,
    )
    if cfg.physics.formulation == "primitive":
        with torch.no_grad():
            u_bc, v_bc, _ = predict_velocity_pressure(
                model, xy_bc_val, formulation=cfg.physics.formulation
            )
    else:
        u_bc, v_bc, _ = predict_velocity_pressure(
            model, xy_bc_val, formulation=cfg.physics.formulation, create_graph=False
        )
    uv_err = torch.cat([u_bc, v_bc], dim=1) - uv_bc_val
    bc_u_rmse = float(torch.sqrt(torch.mean(uv_err[:, 0] ** 2)).item())
    bc_v_rmse = float(torch.sqrt(torch.mean(uv_err[:, 1] ** 2)).item())
    bc_total_rmse = float(torch.sqrt(torch.mean(uv_err**2)).item())

    # Vortex core diagnostics
    vortex = locate_primary_vortex(grid_x, grid_y, u_grid, v_grid)

    # Interior mask excludes the two singular top corners (0, L) and (L, L)
    # where velocity jumps discontinuously and PDE residuals are mathematically unbounded.
    corner_radius = 0.05 * cfg.physics.length
    dist_tl = np.hypot(grid_x, grid_y - cfg.physics.length)
    dist_tr = np.hypot(grid_x - cfg.physics.length, grid_y - cfg.physics.length)
    interior_mask = (dist_tl > corner_radius) & (dist_tr > corner_radius)

    metrics: dict[str, Any] = {
        "experiment_name": cfg.experiment_name,
        "reynolds": cfg.physics.reynolds,
        "formulation": cfg.physics.formulation,
        "architecture": cfg.model.architecture,
        "grid_size": grid_size,
        "pde_residuals": {
            "interior_continuity_rms": float(np.sqrt(np.mean(r_cont_grid[interior_mask] ** 2))),
            "interior_momentum_x_rms": float(np.sqrt(np.mean(r_mom_x_grid[interior_mask] ** 2))),
            "interior_momentum_y_rms": float(np.sqrt(np.mean(r_mom_y_grid[interior_mask] ** 2))),
            "interior_total_rms": float(np.sqrt(np.mean(residual_grid[interior_mask] ** 2))),
            "median_total": float(np.median(residual_grid)),
            "full_grid_total_rms": float(np.sqrt(np.mean(residual_grid**2))),
        },
        "boundary_error": {
            "u_rmse": bc_u_rmse,
            "v_rmse": bc_v_rmse,
            "total_rmse": bc_total_rmse,
        },
        "primary_vortex": vortex,
    }

    # Ghia et al. (1982) quantitative validation
    ghia_result = None
    if cfg.evaluation.run_ghia_benchmark:
        ghia_result = evaluate_against_ghia(
            model=model,
            reynolds=cfg.physics.reynolds,
            device=device,
            dtype=dtype,
            formulation=cfg.physics.formulation,
            length=cfg.physics.length,
            u_lid=cfg.physics.u_lid,
        )
        if ghia_result is not None:
            ref = get_ghia_reference(cfg.physics.reynolds)
            ghia_metrics = ghia_result.summary_dict()
            if ref is not None:
                ghia_metrics["ref_vortex_center"] = list(ref.primary_vortex_center)
                ghia_metrics["ref_psi_min"] = ref.primary_vortex_psi_min
                ghia_metrics["vortex_center_dist"] = float(
                    np.hypot(
                        vortex["x_center"] - ref.primary_vortex_center[0],
                        vortex["y_center"] - ref.primary_vortex_center[1],
                    )
                )
            metrics["ghia_1982"] = ghia_metrics
            plot_ghia_comparison(ghia_result, fig_dir / "ghia_comparison.png")

    # Save structured numerical outputs
    np.savez_compressed(
        out_dir / "fields.npz",
        x=grid_x,
        y=grid_y,
        u=u_grid,
        v=v_grid,
        p=p_grid,
        vorticity=vorticity_grid,
        r_cont=r_cont_grid,
        r_mom_x=r_mom_x_grid,
        r_mom_y=r_mom_y_grid,
        pde_residual=residual_grid,
    )

    if cfg.evaluation.export_vtk:
        speed_grid = np.sqrt(u_grid**2 + v_grid**2)
        export_vtk_structured_points(
            grid_x=grid_x,
            grid_y=grid_y,
            u_grid=u_grid,
            v_grid=v_grid,
            scalars={
                "speed": speed_grid,
                "pressure": p_grid,
                "vorticity": vorticity_grid,
                "pde_residual": residual_grid,
            },
            save_path=out_dir / "fields.vtk",
        )

    # Diagnostic figures
    plot_cfd_dashboard(
        grid_x=grid_x,
        grid_y=grid_y,
        u_grid=u_grid,
        v_grid=v_grid,
        p_grid=p_grid,
        vorticity_grid=vorticity_grid,
        residual_grid=residual_grid,
        save_path=fig_dir / "cfd_dashboard.png",
        title=(
            f"Lid-Driven Cavity (Re={cfg.physics.reynolds:g}, "
            f"{cfg.physics.formulation}, {cfg.model.architecture})"
        ),
        vortex_center=(vortex["x_center"], vortex["y_center"]),
    )
    plot_velocity_magnitude(
        grid_x.ravel(),
        grid_y.ravel(),
        u_grid.ravel(),
        v_grid.ravel(),
        save_path=fig_dir / "cavity_velocity.png",
        title=f"Velocity Magnitude |u| (Re={cfg.physics.reynolds:g})",
    )

    if history is None:
        hist_path = out_dir / "history.json"
        if hist_path.exists():
            history = json.loads(hist_path.read_text(encoding="utf-8"))
    if history:
        plot_training_history(history, fig_dir / "training_history.png")

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def evaluate_pinn_checkpoint(
    checkpoint_path: str | Path,
    config_path: str | Path | None = None,
    device_str: str = "auto",
    output_dir: str | Path | None = None,
    grid_size: int | None = None,
) -> dict[str, Any]:
    """Load a saved PINN checkpoint and evaluate it against PDE residuals and Ghia (1982)."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = resolve_device(device_str)
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)

    if config_path is not None:
        cfg = load_config(config_path)
    elif "config" in payload:
        cfg = config_from_dict(payload["config"])
    else:
        raise ValueError("No configuration found in checkpoint; pass config_path explicitly.")

    if grid_size is not None:
        cfg.evaluation.grid_size = grid_size

    dtype = resolve_dtype(cfg.training.dtype)
    model = build_model(cfg).to(device=device, dtype=dtype)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    if output_dir is not None:
        out_dir = Path(output_dir)
    elif ckpt_path.parent.name == "checkpoints":
        out_dir = ckpt_path.parent.parent
    else:
        out_dir = ckpt_path.parent

    print(f"[cfd-torch-labs] Evaluating checkpoint: {ckpt_path} on {device}")
    return evaluate_experiment(
        model=model,
        cfg=cfg,
        run_dir=out_dir,
        device=device,
        dtype=dtype,
    )
