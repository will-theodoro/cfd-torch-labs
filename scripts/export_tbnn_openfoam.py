"""Compatibility wrapper for ``scripts/openfoam/export_tbnn_openfoam.py``."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.openfoam.export_tbnn_openfoam import (  # noqa: E402
    OpenFOAMTBNNWrapper,
    export_tbnn_checkpoint,
    main,
    parse_args,
)

__all__ = [
    "OpenFOAMTBNNWrapper",
    "export_tbnn_checkpoint",
    "main",
    "parse_args",
]

if __name__ == "__main__":
    main()
