"""Unified extensible experiment launcher for cfd-torch-labs.

Supports plugging in new CFD/SciML methods via ``METHOD_REGISTRY`` without changing
the CLI dispatcher.

Examples:
    uv run python run.py --list-methods
    uv run python run.py --method pinn --config configs/pinn/cavity_re100_primitive.yaml
    uv run python run.py --method tbnn --config configs/turbulence/gen1_ling2016/ling2016_duct_synthetic.yaml
"""

from __future__ import annotations

import argparse

from src.core.registry import METHOD_REGISTRY, MODEL_REGISTRY
from src.pipelines.pinn_config import load_config
from src.pipelines.tbnn_config import load_tbnn_config
from src.pipelines.tbnn_runner import train_tbnn
from train import train as train_pinn


@METHOD_REGISTRY.register("pinn")
def _run_pinn(
    config: str,
    device: str,
    seed: int | None,
    run_dir: str | None,
    skip_eval: bool,
) -> None:
    cfg = load_config(config)
    if seed is not None:
        cfg.seed = seed
    train_pinn(cfg, device_str=device, run_dir=run_dir, skip_eval=skip_eval)


@METHOD_REGISTRY.register("tbnn")
def _run_tbnn(
    config: str,
    device: str,
    seed: int | None,
    run_dir: str | None,
    skip_eval: bool,
) -> None:
    cfg = load_tbnn_config(config)
    if seed is not None:
        cfg.seed = seed
    train_tbnn(cfg, device_str=device, run_dir=run_dir, skip_eval=skip_eval)


_DEFAULT_CONFIGS: dict[str, str] = {
    "pinn": "configs/pinn/cavity_re100_primitive.yaml",
    "tbnn": "configs/turbulence/gen1_ling2016/ling2016_duct_synthetic.yaml",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified CFD experiment runner (PINN, TBNN, and future methods)."
    )
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        help=f"Registered experiment method ({', '.join(METHOD_REGISTRY.list())}).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (defaults per method).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="List all registered CFD methods and models and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.list_methods:
        print("Registered methods:", ", ".join(METHOD_REGISTRY.list()))
        print("Registered models: ", ", ".join(MODEL_REGISTRY.list()))
        return

    if args.method is None:
        raise SystemExit("Please specify --method (or use --list-methods).")

    runner = METHOD_REGISTRY.get(args.method)
    cfg_path = args.config or _DEFAULT_CONFIGS.get(args.method.lower())
    if cfg_path is None:
        raise SystemExit(f"No default config for method {args.method!r}; pass --config.")

    runner(
        config=cfg_path,
        device=args.device,
        seed=args.seed,
        run_dir=args.run_dir,
        skip_eval=args.skip_eval,
    )


if __name__ == "__main__":
    main()
