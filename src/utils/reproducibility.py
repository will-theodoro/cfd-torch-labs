"""Reproducibility, cross-platform device/dtype resolution (CUDA/MPS/CPU), and metadata capture."""

from __future__ import annotations

import platform
import random
import subprocess
import sys
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch


def is_mps_available() -> bool:
    """Return True when Apple Silicon Metal Performance Shaders (MPS) backend is available."""
    mps_backend = getattr(torch.backends, "mps", None)
    return bool(mps_backend is not None and mps_backend.is_available())


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible cross-platform experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if is_mps_available() and hasattr(torch, "mps"):
        torch.mps.manual_seed(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto', 'cuda', 'mps', or 'cpu' into a torch.device (Windows/Linux/macOS).

    Note:
        Apple Metal Performance Shaders (``mps``) only supports ``float32`` (no ``float64``).
        All ``float64`` mathematical verification tests and high-precision spectral solves
        should run on ``cpu`` or ``cuda``.
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if is_mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested via --device cuda, but no CUDA device is available.")
    if resolved.type == "mps" and not is_mps_available():
        raise RuntimeError(
            "MPS requested via --device mps, but Apple Metal (MPS) is not available on this host."
        )
    return resolved


def resolve_dtype(dtype_name: str) -> torch.dtype:
    """Convert string dtype name ('float32' or 'float64') into torch.dtype."""
    mapping = {
        "float32": torch.float32,
        "float64": torch.float64,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name!r}. Choose from {tuple(mapping)}.")
    return mapping[dtype_name]


def _get_git_info() -> dict[str, Any]:
    """Return current git commit hash and dirty flag when inside a git repo."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return {"commit": commit, "dirty": bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def collect_environment_metadata(seed: int, device: torch.device) -> dict[str, Any]:
    """Capture hardware, OS, software, and git metadata for experiment provenance."""
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "os": platform.system(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "mps_available": is_mps_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git": _get_git_info(),
    }
    return meta
