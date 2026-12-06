"""Standalone evaluation, Ghia (1982) validation, and ParaView export CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.config import config_from_dict, load_config
from src.evaluation import evaluate_experiment
from src.models.pinn import build_model
from src.utils.reproducibility import resolve_device, resolve_dtype


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained CFD PINN checkpoint against physics and Ghia (1982)."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint (.pt) file (e.g., outputs/runs/.../checkpoints/best.pt).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config override (defaults to config embedded in checkpoint).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for figures/metrics (defaults to checkpoint's run directory).",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=None,
        help="Optional evaluation grid resolution override (N x N).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Compute device selection.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = resolve_device(args.device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)

    if args.config is not None:
        cfg = load_config(args.config)
    elif "config" in payload:
        cfg = config_from_dict(payload["config"])
    else:
        raise ValueError("No configuration found in checkpoint; pass --config explicitly.")

    if args.grid_size is not None:
        cfg.evaluation.grid_size = args.grid_size

    dtype = resolve_dtype(cfg.training.dtype)
    model = build_model(cfg).to(device=device, dtype=dtype)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
    elif ckpt_path.parent.name == "checkpoints":
        out_dir = ckpt_path.parent.parent
    else:
        out_dir = ckpt_path.parent

    print(f"[cfd-torch-labs] Evaluating checkpoint: {ckpt_path} on {device}")
    metrics = evaluate_experiment(
        model=model,
        cfg=cfg,
        run_dir=out_dir,
        device=device,
        dtype=dtype,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
