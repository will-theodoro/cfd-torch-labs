"""Unified extensible Hydra-powered experiment launcher for cfd-torch-labs.

Supports training, standalone checkpoint evaluation (``--checkpoint``), modular Hydra
config composition (``dataset/``, ``features/``, ``model/``, ``training/``), arbitrary
CLI dotlist overrides, and ``--multirun`` Cartesian sweeps.

Examples:
    uv run python run.py --list-methods
    uv run python run.py --method pinn --config configs/pinn/cavity_re100_primitive.yaml
    uv run python run.py --method pinn --checkpoint outputs/runs/.../checkpoints/best.pt --grid-size 129
    uv run python run.py --method tbnn --config configs/turbulence/gen1_ling2016/ling2016_duct_synthetic.yaml training.lr=1e-3
    uv run python run.py --method tbnn --checkpoint outputs/runs/.../checkpoints/best.pt
    uv run python run.py --method tbnn dataset=mcconkey_duct features=wu2018_wu47 model=residual_tbnn training=tbnn_mcconkey_dns
    uv run python run.py --method tbnn --print-config dataset=duct_synthetic model=ensemble_tbnn features=wu2018_wu47
    uv run python run.py --method tbnn --multirun seed=42,123 training.lr=1e-3,2e-3
"""

from __future__ import annotations

import argparse
import json

import yaml

from src.core.registry import METHOD_REGISTRY, MODEL_REGISTRY
from src.pipelines.hydra_utils import expand_multirun_overrides
from src.pipelines.pinn_config import config_to_dict, load_config
from src.pipelines.pinn_evaluation import evaluate_pinn_checkpoint
from src.pipelines.pinn_runner import train_pinn
from src.pipelines.tbnn_config import load_tbnn_config, tbnn_config_to_dict
from src.pipelines.tbnn_runner import evaluate_tbnn_checkpoint, train_tbnn


@METHOD_REGISTRY.register("pinn")
def _run_pinn(
    config: str | None,
    device: str,
    seed: int | None,
    run_dir: str | None,
    skip_eval: bool,
    overrides: list[str] | None = None,
    print_config: bool = False,
    checkpoint: str | None = None,
    output_dir: str | None = None,
    grid_size: int | None = None,
) -> None:
    if checkpoint is not None:
        metrics = evaluate_pinn_checkpoint(
            checkpoint_path=checkpoint,
            config_path=config,
            device_str=device,
            output_dir=output_dir or run_dir,
            grid_size=grid_size,
        )
        print(json.dumps(metrics, indent=2))
        return

    assert config is not None
    cfg = load_config(config, overrides=overrides)
    if seed is not None:
        cfg.seed = seed
    if print_config:
        print(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
        return
    train_pinn(cfg, device_str=device, run_dir=run_dir, skip_eval=skip_eval)


@METHOD_REGISTRY.register("tbnn")
def _run_tbnn(
    config: str | None,
    device: str,
    seed: int | None,
    run_dir: str | None,
    skip_eval: bool,
    overrides: list[str] | None = None,
    print_config: bool = False,
    checkpoint: str | None = None,
    output_dir: str | None = None,
    grid_size: int | None = None,
) -> None:
    del grid_size  # unused for TBNN checkpoints
    if checkpoint is not None:
        metrics = evaluate_tbnn_checkpoint(
            checkpoint_path=checkpoint,
            device_str=device,
            output_dir=output_dir or run_dir,
        )
        print(json.dumps(metrics, indent=2))
        return

    assert config is not None
    cfg = load_tbnn_config(config, overrides=overrides)
    if seed is not None:
        cfg.seed = seed
    if print_config:
        print(yaml.safe_dump(tbnn_config_to_dict(cfg), sort_keys=False))
        return
    train_tbnn(cfg, device_str=device, run_dir=run_dir, skip_eval=skip_eval)


_DEFAULT_CONFIGS: dict[str, str] = {
    "pinn": "configs/pinn_config.yaml",
    "tbnn": "configs/config.yaml",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Hydra-powered CFD experiment runner (PINN, TBNN, and future methods)."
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
        help="Path to Hydra YAML config file (defaults to configs/config.yaml or configs/pinn_config.yaml).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Evaluate an existing checkpoint (.pt) instead of training.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for standalone --checkpoint evaluation.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=None,
        help="Optional evaluation grid resolution override (N x N, PINN --checkpoint mode).",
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
        "-m",
        "--multirun",
        action="store_true",
        help="Expand comma-separated Hydra overrides (e.g. seed=42,123) into a Cartesian sweep.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the resolved Hydra configuration YAML and exit without training.",
    )
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="List all registered CFD methods and models and exit.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional Hydra dotlist overrides (e.g. dataset=mcconkey_duct training.lr=1e-3).",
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
    if args.checkpoint is not None:
        runner(
            config=args.config,
            device=args.device,
            seed=args.seed,
            run_dir=args.run_dir,
            skip_eval=args.skip_eval,
            checkpoint=args.checkpoint,
            output_dir=args.output_dir,
            grid_size=args.grid_size,
        )
        return

    cfg_path = args.config or _DEFAULT_CONFIGS.get(args.method.lower())
    if cfg_path is None:
        raise SystemExit(f"No default config for method {args.method!r}; pass --config.")

    override_batches = (
        expand_multirun_overrides(args.overrides) if args.multirun else [list(args.overrides)]
    )
    for idx, ov_batch in enumerate(override_batches, start=1):
        if len(override_batches) > 1:
            print(f"[cfd-torch-labs:multirun] Run {idx}/{len(override_batches)} overrides={ov_batch}")
        runner(
            config=cfg_path,
            device=args.device,
            seed=args.seed,
            run_dir=args.run_dir if len(override_batches) == 1 else None,
            skip_eval=args.skip_eval,
            overrides=ov_batch or None,
            print_config=args.print_config,
        )


if __name__ == "__main__":
    main()
