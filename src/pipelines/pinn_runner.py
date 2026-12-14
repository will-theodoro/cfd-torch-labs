"""Two-stage (Adam + L-BFGS) PINN training runner for 2D Lid-Driven Cavity CFD."""

from __future__ import annotations

import csv
import gc
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.data.pinn_sampler import sample_boundary_points, sample_collocation_points
from src.models.pinn import build_model
from src.physics.navier_stokes import compute_navier_stokes_2d, predict_velocity_pressure
from src.pipelines.pinn_config import ExperimentConfig, config_to_dict, save_config
from src.pipelines.pinn_evaluation import evaluate_experiment
from src.utils.reproducibility import (
    collect_environment_metadata,
    resolve_device,
    resolve_dtype,
    set_seed,
)
from src.utils.telemetry import HardwareTelemetry, save_telemetry


def compute_total_loss(
    model: nn.Module,
    xy_col: torch.Tensor,
    xy_bc: torch.Tensor,
    uv_bc: torch.Tensor,
    p_ref_pt: torch.Tensor,
    cfg: ExperimentConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted PDE, boundary, and pressure-gauge losses."""
    assert cfg.physics.nu is not None
    state = compute_navier_stokes_2d(
        model=model,
        xy=xy_col,
        nu=cfg.physics.nu,
        rho=cfg.physics.rho,
        formulation=cfg.physics.formulation,
    )

    loss_cont = torch.mean(state.r_cont**2)
    loss_mom = torch.mean(state.r_mom_x**2) + torch.mean(state.r_mom_y**2)

    u_bc, v_bc, _ = predict_velocity_pressure(
        model, xy_bc, formulation=cfg.physics.formulation, create_graph=True
    )
    uv_pred_bc = torch.cat([u_bc, v_bc], dim=1)
    loss_bc = torch.mean((uv_pred_bc - uv_bc) ** 2)

    if cfg.training.pressure_gauge == "mean":
        loss_p = torch.mean(state.p) ** 2
    else:
        p_ref = model(p_ref_pt)[:, -1:]
        loss_p = torch.mean(p_ref**2)

    w = cfg.training.loss_weights
    total = (
        w.continuity * loss_cont
        + w.momentum * loss_mom
        + w.boundary * loss_bc
        + w.pressure * loss_p
    )

    terms = {
        "total": float(total.detach().item()),
        "pde_cont": float(loss_cont.detach().item()),
        "pde_mom": float(loss_mom.detach().item()),
        "bc": float(loss_bc.detach().item()),
        "pressure": float(loss_p.detach().item()),
    }
    return total, terms


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: ExperimentConfig,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    adam_cfg = cfg.training.adam
    if adam_cfg.scheduler == "none" or adam_cfg.epochs <= 0:
        return None
    if adam_cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(adam_cfg.epochs, 1), eta_min=adam_cfg.min_lr
        )
    if adam_cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=adam_cfg.step_size, gamma=adam_cfg.gamma
        )
    raise ValueError(f"Unsupported scheduler: {adam_cfg.scheduler!r}")


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    cfg: ExperimentConfig,
    best_loss: float,
    stage: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": config_to_dict(cfg),
            "best_loss": float(best_loss),
            "stage": stage,
        },
        path,
    )


def _write_history(history: list[dict[str, Any]], run_dir: Path) -> None:
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if not history:
        return
    fieldnames = list(history[0].keys())
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def train_pinn(
    cfg: ExperimentConfig,
    device_str: str = "auto",
    run_dir: str | Path | None = None,
    skip_eval: bool = False,
) -> tuple[Path, dict[str, Any] | None]:
    """Execute full reproducible two-stage PINN training and post-training evaluation."""
    device = resolve_device(device_str)
    dtype = resolve_dtype(cfg.training.dtype)
    set_seed(cfg.seed, deterministic=cfg.deterministic)

    if run_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(cfg.output_root) / f"{cfg.experiment_name}_{timestamp}"
    else:
        out_dir = Path(run_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    save_config(cfg, out_dir / "config.yaml")
    metadata = collect_environment_metadata(cfg.seed, device)
    metadata["dtype"] = cfg.training.dtype

    print(f"[cfd-torch-labs] Experiment: {cfg.experiment_name}", flush=True)
    print(
        f"[cfd-torch-labs] Device: {device} | Dtype: {cfg.training.dtype} | Seed: {cfg.seed}",
        flush=True,
    )
    print(
        f"[cfd-torch-labs] Physics: Re={cfg.physics.reynolds:g}, nu={cfg.physics.nu:.6g}, "
        f"rho={cfg.physics.rho:g}, formulation={cfg.physics.formulation}",
        flush=True,
    )
    print(f"[cfd-torch-labs] Output directory: {out_dir}", flush=True)

    model = build_model(cfg).to(device=device, dtype=dtype)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    metadata["trainable_parameters"] = n_params
    print(f"[cfd-torch-labs] Model: {cfg.model.architecture} ({n_params:,} params)", flush=True)

    p_ref_pt = torch.tensor([cfg.training.pressure_ref_point], device=device, dtype=dtype)

    xy_col = sample_collocation_points(
        n_points=cfg.sampling.n_collocation,
        device=device,
        method=cfg.sampling.method,
        length=cfg.physics.length,
        seed=cfg.seed,
        dtype=dtype,
    )
    xy_bc, uv_bc = sample_boundary_points(
        n_per_edge=cfg.sampling.n_boundary_per_edge,
        device=device,
        method=cfg.sampling.method,
        u_lid=cfg.physics.u_lid,
        length=cfg.physics.length,
        corner_eps=cfg.sampling.corner_eps,
        seed=cfg.seed,
        dtype=dtype,
    )

    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    metrics: dict[str, Any] | None = None

    telemetry = HardwareTelemetry(
        device=device,
        dtype=dtype,
        label="pinn",
        track_tracemalloc=True,
        reset_cuda_peak=True,
    )

    try:
        telemetry.start()
        t_start = time.perf_counter()

        # ------------------------------------------------------------------
        # Stage 1: Adam + Learning-Rate Scheduler
        # ------------------------------------------------------------------
        adam_cfg = cfg.training.adam
        if adam_cfg.epochs > 0:
            print(
                f"\n--- Stage 1: Adam ({adam_cfg.epochs} epochs, lr={adam_cfg.lr:.2e}, "
                f"scheduler={adam_cfg.scheduler}) ---"
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=adam_cfg.lr)
            scheduler = _build_scheduler(optimizer, cfg)
            log_every = cfg.training.log_every
            resample_every = cfg.sampling.resample_every

            model.train()
            for epoch in range(1, adam_cfg.epochs + 1):
                if resample_every > 0 and epoch > 1 and (epoch - 1) % resample_every == 0:
                    xy_col = sample_collocation_points(
                        n_points=cfg.sampling.n_collocation,
                        device=device,
                        method=cfg.sampling.method,
                        length=cfg.physics.length,
                        seed=cfg.seed + epoch,
                        dtype=dtype,
                    )
                    xy_bc, uv_bc = sample_boundary_points(
                        n_per_edge=cfg.sampling.n_boundary_per_edge,
                        device=device,
                        method=cfg.sampling.method,
                        u_lid=cfg.physics.u_lid,
                        length=cfg.physics.length,
                        corner_eps=cfg.sampling.corner_eps,
                        seed=cfg.seed + epoch,
                        dtype=dtype,
                    )

                optimizer.zero_grad(set_to_none=True)
                loss, terms = compute_total_loss(model, xy_col, xy_bc, uv_bc, p_ref_pt, cfg)
                # Snapshot weights on CPU BEFORE optimizer.step() so best_state matches terms["total"]
                if terms["total"] < best_loss:
                    best_loss = terms["total"]
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }

                loss.backward()
                if adam_cfg.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), adam_cfg.grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                if epoch == 1 or epoch % log_every == 0 or epoch == adam_cfg.epochs:
                    lr_now = optimizer.param_groups[0]["lr"]
                    history.append({"stage": "adam", "step": epoch, "lr": lr_now, **terms})
                    telemetry.record_epoch(epoch, sync_cuda=False)
                    print(
                        f"[Adam {epoch:05d}/{adam_cfg.epochs}] "
                        f"Total: {terms['total']:.3e} | Mom: {terms['pde_mom']:.3e} | "
                        f"Cont: {terms['pde_cont']:.3e} | BC: {terms['bc']:.3e} | "
                        f"P: {terms['pressure']:.3e} | lr: {lr_now:.2e}",
                        flush=True,
                    )

            if best_state is not None:
                model.load_state_dict({k: v.to(device=device) for k, v in best_state.items()})
                _save_checkpoint(ckpt_dir / "adam_best.pt", model, cfg, best_loss, stage="adam")

        # ------------------------------------------------------------------
        # Stage 2: L-BFGS Refinement on fixed low-discrepancy collocation set
        # ------------------------------------------------------------------
        lbfgs_cfg = cfg.training.lbfgs
        if lbfgs_cfg.enabled and lbfgs_cfg.max_iter > 0:
            print(
                f"\n--- Stage 2: L-BFGS (max_iter={lbfgs_cfg.max_iter}, "
                f"line_search={lbfgs_cfg.line_search_fn}) ---"
            )
            xy_col_fixed = sample_collocation_points(
                n_points=cfg.sampling.n_collocation,
                device=device,
                method=cfg.sampling.method,
                length=cfg.physics.length,
                seed=cfg.seed,
                dtype=dtype,
            )
            xy_bc_fixed, uv_bc_fixed = sample_boundary_points(
                n_per_edge=cfg.sampling.n_boundary_per_edge,
                device=device,
                method=cfg.sampling.method,
                u_lid=cfg.physics.u_lid,
                length=cfg.physics.length,
                corner_eps=cfg.sampling.corner_eps,
                seed=cfg.seed,
                dtype=dtype,
            )

            lbfgs = torch.optim.LBFGS(
                model.parameters(),
                lr=lbfgs_cfg.lr,
                max_iter=lbfgs_cfg.max_iter,
                history_size=lbfgs_cfg.history_size,
                line_search_fn=lbfgs_cfg.line_search_fn,
                tolerance_grad=lbfgs_cfg.tolerance_grad,
                tolerance_change=lbfgs_cfg.tolerance_change,
            )

            eval_counter = {"n": 0}
            lbfgs_log_every = max(cfg.training.log_every // 2, 25)
            model.train()

            def closure() -> torch.Tensor:
                nonlocal best_loss, best_state
                lbfgs.zero_grad(set_to_none=True)
                loss, terms = compute_total_loss(
                    model, xy_col_fixed, xy_bc_fixed, uv_bc_fixed, p_ref_pt, cfg
                )
                loss.backward()
                eval_counter["n"] += 1
                step = eval_counter["n"]

                if terms["total"] < best_loss:
                    best_loss = terms["total"]
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }

                if step == 1 or step % lbfgs_log_every == 0:
                    history.append({"stage": "lbfgs", "step": step, "lr": lbfgs_cfg.lr, **terms})
                    print(
                        f"[L-BFGS eval {step:05d}] "
                        f"Total: {terms['total']:.3e} | Mom: {terms['pde_mom']:.3e} | "
                        f"Cont: {terms['pde_cont']:.3e} | BC: {terms['bc']:.3e} | "
                        f"P: {terms['pressure']:.3e}",
                        flush=True,
                    )
                return loss

            lbfgs.step(closure)

            _, final_terms = compute_total_loss(
                model, xy_col_fixed, xy_bc_fixed, uv_bc_fixed, p_ref_pt, cfg
            )
            history.append(
                {"stage": "lbfgs", "step": eval_counter["n"], "lr": lbfgs_cfg.lr, **final_terms}
            )
            print(
                f"[L-BFGS final ({eval_counter['n']} evals)] "
                f"Total: {final_terms['total']:.3e} | Mom: {final_terms['pde_mom']:.3e} | "
                f"Cont: {final_terms['pde_cont']:.3e} | BC: {final_terms['bc']:.3e}"
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t_start
        metadata["training_time_seconds"] = round(elapsed, 3)
        metadata["best_loss"] = float(best_loss)
        pinn_epochs = int(adam_cfg.epochs)
        pinn_ms_per_epoch = (elapsed * 1000.0) / pinn_epochs if pinn_epochs > 0 else None
        pinn_train_stage: dict[str, Any] = {
            "wall_time_s": round(elapsed, 4),
            "adam_epochs": pinn_epochs,
            "ms_per_epoch": round(pinn_ms_per_epoch, 4) if pinn_ms_per_epoch is not None else None,
        }
        if device.type == "cuda":
            pinn_train_stage["peak_vram_mb"] = round(
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 4
            )
            pinn_train_stage["reserved_vram_mb"] = round(
                float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0), 4
            )
        telemetry.record_stage("training", pinn_train_stage)

        _save_checkpoint(ckpt_dir / "last.pt", model, cfg, best_loss, stage="final")
        if best_state is not None:
            model.load_state_dict({k: v.to(device=device) for k, v in best_state.items()})
        _save_checkpoint(ckpt_dir / "best.pt", model, cfg, best_loss, stage="best")

        _write_history(history, out_dir)
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(
            f"\n[cfd-torch-labs] Training finished in {elapsed:.2f}s | Best loss: {best_loss:.3e}"
        )

        if not skip_eval:
            print("[cfd-torch-labs] Running post-training CFD diagnostics & benchmarks...")
            with HardwareTelemetry(
                device=device,
                dtype=dtype,
                label="pinn_eval",
                track_tracemalloc=True,
                reset_cuda_peak=False,
            ) as eval_tel:
                metrics = evaluate_experiment(
                    model=model,
                    cfg=cfg,
                    run_dir=out_dir,
                    device=device,
                    dtype=dtype,
                    history=history,
                )
            telemetry.record_stage("evaluation", eval_tel.report)
            if "ghia_1982" in metrics:
                g = metrics["ghia_1982"]
                print(
                    f"[Ghia 1982 Re={g['reynolds']}] "
                    f"u rel-L2: {g['u_rel_l2']:.2%} | v rel-L2: {g['v_rel_l2']:.2%} | "
                    f"Vortex: ({metrics['primary_vortex']['x_center']:.4f}, "
                    f"{metrics['primary_vortex']['y_center']:.4f}), "
                    f"psi_min={metrics['primary_vortex']['psi_min']:.5f}"
                )
            print(f"[cfd-torch-labs] Artifacts saved under: {out_dir}")

        telemetry.set_num_epochs(pinn_epochs)
        tel_report = telemetry.stop()
        if pinn_ms_per_epoch is not None:
            tel_report["ms_per_epoch"] = round(pinn_ms_per_epoch, 4)
        save_telemetry(out_dir / "hardware_telemetry.json", tel_report)
        print(telemetry.format_summary(tel_report), flush=True)
    finally:
        if telemetry.is_active:
            telemetry.stop()
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    return out_dir, metrics


train = train_pinn
