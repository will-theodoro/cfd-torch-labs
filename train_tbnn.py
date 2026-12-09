"""CLI entry point for training TBNN turbulence closures (Ling 2016 and evolutions)."""

from __future__ import annotations

import argparse

from src.pipelines.tbnn_config import load_tbnn_config
from src.pipelines.tbnn_runner import train_tbnn


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Tensor Basis Neural Network (TBNN) for RANS turbulence closure."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/turbulence/gen1_ling2016/ling2016_duct_synthetic.yaml",
        help="Path to TBNN YAML experiment configuration.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Compute device selection.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Explicit output directory for this run.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip post-training evaluation and plotting.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional Hydra dotlist overrides (e.g. training.lr=1e-3 model.hidden_dim=128).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_tbnn_config(args.config, overrides=args.overrides or None)
    if args.seed is not None:
        cfg.seed = args.seed
    train_tbnn(cfg, device_str=args.device, run_dir=args.run_dir, skip_eval=args.skip_eval)


if __name__ == "__main__":
    main()
