"""Compatibility wrapper for ``scripts/data/prepare_mcconkey_duct.py``."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.data.prepare_mcconkey_duct import (  # noqa: E402
    convert_csv_case,
    convert_mcconkey_csv_pair,
    convert_npy_case,
    discover_duct_cases,
    main,
    parse_args,
)

__all__ = [
    "convert_csv_case",
    "convert_mcconkey_csv_pair",
    "convert_npy_case",
    "discover_duct_cases",
    "main",
    "parse_args",
]

if __name__ == "__main__":
    main()
