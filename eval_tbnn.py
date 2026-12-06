"""Standalone evaluation CLI for trained TBNN checkpoints."""

from __future__ import annotations

import argparse
import json

from src.tbnn_pipeline import evaluate_tbnn_checkpoint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained TBNN checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to TBNN checkpoint (.pt) file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional output directory for figures and metrics.",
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
    metrics = evaluate_tbnn_checkpoint(
        checkpoint_path=args.checkpoint,
        device_str=args.device,
        output_dir=args.output_dir,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
