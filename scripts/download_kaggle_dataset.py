"""Compatibility wrapper for ``scripts/data/download_kaggle_dataset.py``."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.data.download_kaggle_dataset import (  # noqa: E402
    KaggleDatasetSpec,
    download_dataset,
    has_kaggle_cli_auth,
    main,
    parse_args,
    resolve_kaggle_credentials,
    safe_extract_zip,
    write_dataset_manifest,
)

__all__ = [
    "KaggleDatasetSpec",
    "download_dataset",
    "has_kaggle_cli_auth",
    "main",
    "parse_args",
    "resolve_kaggle_credentials",
    "safe_extract_zip",
    "write_dataset_manifest",
]

if __name__ == "__main__":
    main()
