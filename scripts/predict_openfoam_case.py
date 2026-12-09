"""Compatibility wrapper for ``scripts/openfoam/predict_openfoam_case.py``."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.openfoam.predict_openfoam_case import (  # noqa: E402
    main,
    parse_args,
    predict_openfoam_time_dir,
)

__all__ = [
    "main",
    "parse_args",
    "predict_openfoam_time_dir",
]

if __name__ == "__main__":
    main()
