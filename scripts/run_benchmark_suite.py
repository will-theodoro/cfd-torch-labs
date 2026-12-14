"""Single-command runner for reproducible cross-generation TBNN benchmark suites."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.pipelines.benchmark_suite import run_benchmark_suite  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a reproducible multi-generation TBNN benchmark suite."
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="configs/turbulence/suites/leave_re_out_duct_synthetic.yaml",
        help="Path to benchmark suite YAML manifest.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epochs override (useful for quick smoke checks).",
    )
    parser.add_argument(
        "--disable-aposteriori",
        action="store_true",
        help="Skip 2D DST-I a posteriori solves across suite entries.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run in explicit smoke-test mode (fewer seeds/epochs; NOT for scientific claims).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run_benchmark_suite(
        suite_path=args.suite,
        device_str=args.device,
        output_dir=args.output_dir,
        seed_override=args.seed,
        epochs_override=args.epochs,
        disable_aposteriori=args.disable_aposteriori,
        quick=args.quick,
    )
    print(json.dumps(summary["results"], indent=2))


if __name__ == "__main__":
    main()
