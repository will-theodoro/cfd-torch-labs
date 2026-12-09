"""Hydra + OmegaConf composition utilities for reproducible CFD/SciML experiments.

Provides a clean, re-entrant wrapper over Hydra's Compose API so configs can be:
  1. Composed from modular groups under ``configs/`` (``dataset/``, ``features/``,
     ``model/``, ``training/``, ``turbulence/``, ``pinn/``) with arbitrary CLI overrides;
  2. Loaded directly from standalone YAML files outside ``configs/`` (e.g., temporary
     files in unit tests or user scratch scripts) with dotlist override merging;
  3. Expanded into Cartesian sweeps via ``expand_multirun_overrides`` without mutating
     the working directory.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

DEFAULT_CONFIG_ROOT = Path(__file__).resolve().parents[2] / "configs"


def compose_hydra_config(
    config_name: str,
    overrides: list[str] | None = None,
    config_root: str | Path | None = None,
) -> dict[str, Any]:
    """Compose a Hydra config by name relative to ``config_root`` and return a resolved dict."""
    root = Path(config_root).resolve() if config_root is not None else DEFAULT_CONFIG_ROOT.resolve()
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(root)):
        cfg = compose(config_name=config_name, overrides=list(overrides or []))
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    return dict(resolved)


def load_hydra_yaml(
    path: str | Path,
    overrides: list[str] | None = None,
    config_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load a YAML experiment config via Hydra Compose (if under ``configs/``) or OmegaConf.

    Args:
        path: Path to a YAML file (either inside ``configs/`` with Hydra ``defaults:``
            or an external standalone YAML file).
        overrides: Optional Hydra dotlist overrides (e.g. ``["training.lr=1e-3", "seed=7"]``).
        config_root: Optional Hydra config root directory (defaults to repository ``configs/``).
    """
    cfg_path = Path(path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    root = Path(config_root).resolve() if config_root is not None else DEFAULT_CONFIG_ROOT.resolve()
    try:
        rel = cfg_path.relative_to(root)
        is_in_root = True
    except ValueError:
        is_in_root = False

    if is_in_root:
        config_name = rel.with_suffix("").as_posix()
        return compose_hydra_config(config_name=config_name, overrides=overrides, config_root=root)

    # Standalone YAML outside configs/ — load and merge dotlist overrides via OmegaConf
    base = OmegaConf.load(cfg_path)
    if overrides:
        clean_overrides = [ov.lstrip("+~") for ov in overrides]
        base = OmegaConf.merge(base, OmegaConf.from_dotlist(clean_overrides))
    resolved = OmegaConf.to_container(base, resolve=True)
    assert isinstance(resolved, dict)
    return dict(resolved)


def expand_multirun_overrides(overrides: list[str]) -> list[list[str]]:
    """Expand comma-separated Hydra sweep overrides into a list of single-run override lists.

    Example:
        ``["seed=42,123", "training.lr=1e-3,2e-3"]`` ->
        ``[["seed=42", "training.lr=1e-3"], ["seed=42", "training.lr=2e-3"], ...]``.

    Bracketed YAML list values such as ``dataset.train_reynolds=[1800,2500]`` are NOT split.
    """
    if not overrides:
        return [[]]

    expanded_axes: list[list[str]] = []
    for ov in overrides:
        if "=" in ov:
            key, val = ov.split("=", 1)
            stripped = val.strip()
            if (
                "," in stripped
                and not (stripped.startswith("[") and stripped.endswith("]"))
                and not (stripped.startswith("{") and stripped.endswith("}"))
            ):
                choices = [f"{key}={item.strip()}" for item in stripped.split(",") if item.strip()]
                expanded_axes.append(choices)
                continue
        expanded_axes.append([ov])

    return [list(combo) for combo in itertools.product(*expanded_axes)]
