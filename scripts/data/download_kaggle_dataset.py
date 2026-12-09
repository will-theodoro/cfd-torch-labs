"""Cross-platform (Windows, Linux, macOS) Kaggle CFD dataset downloader.

Keeps the Git repository lightweight by fetching raw datasets on demand into git-ignored
``data/raw/`` directories instead of committing binary data files.

Authentication (works identically on Windows, Linux, and macOS):
  1. Environment variables ``KAGGLE_USERNAME`` and ``KAGGLE_KEY``, OR
  2. Standard Kaggle credentials file at ``~/.kaggle/kaggle.json`` (or ``$KAGGLE_CONFIG_DIR/kaggle.json``).

Download backends (auto-selected in order):
  1. ``kaggle`` CLI if installed in PATH,
  2. ``kagglehub`` Python library if installed,
  3. Built-in Python stdlib HTTP Basic Auth downloader + safe zip extraction (zero extra deps).

Examples (identical across Windows PowerShell/CMD, Linux bash, and macOS zsh):
  uv run python scripts/download_kaggle_dataset.py --list
  uv run python scripts/download_kaggle_dataset.py --dataset mcconkey-turbulence
  uv run python scripts/download_kaggle_dataset.py --dataset mcconkey-turbulence --prepare-duct
  uv run python scripts/download_kaggle_dataset.py --slug owner/dataset --output-dir data/raw/custom
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class KaggleDatasetSpec:
    """Catalog metadata for a curated CFD dataset hosted on Kaggle."""

    key: str
    slug: str
    default_subdir: str
    description: str
    citation: str


KAGGLE_DATASET_CATALOG: dict[str, KaggleDatasetSpec] = {
    "mcconkey-turbulence": KaggleDatasetSpec(
        key="mcconkey-turbulence",
        slug="ryleymcconkey/ml-turbulence-dataset",
        default_subdir="data/raw/mcconkey",
        description=(
            "Curated RANS + DNS/LES turbulence closure dataset (square duct Re=1100..3500, "
            "periodic hills, bump, curved backward-facing step, converging-diverging channel)."
        ),
        citation="McConkey, Yee & Lien (2021), Scientific Data 8, 255.",
    ),
}


def has_kaggle_cli_auth() -> bool:
    """Detect Kaggle CLI 2.x token/credentials (access_token, credentials.json, KAGGLE_API_TOKEN)."""
    if os.environ.get("KAGGLE_API_TOKEN", "").strip():
        return True
    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", str(Path.home() / ".kaggle")))
    return any((config_dir / fname).exists() for fname in ("access_token", "credentials.json", "kaggle.json"))


def resolve_kaggle_credentials() -> tuple[str, str] | None:
    """Locate legacy Kaggle (username, key) from env vars or ~/.kaggle/kaggle.json."""
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    env_key = os.environ.get("KAGGLE_KEY", "").strip()
    if env_user and env_key:
        return env_user, env_key

    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", str(Path.home() / ".kaggle")))
    cred_file = config_dir / "kaggle.json"
    if cred_file.exists():
        data = json.loads(cred_file.read_text(encoding="utf-8"))
        user = str(data.get("username", "")).strip()
        key = str(data.get("key", "")).strip()
        if user and key:
            return user, key

    return None


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> int:
    """Extract a ZIP archive safely, blocking zip-slip path traversal across all OSes."""
    dest_resolved = dest_dir.resolve()
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_resolved / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe path detected inside archive: {member.filename!r}")
            zf.extract(member, dest_resolved)
            extracted += 1
    return extracted


def _download_via_cli(slug: str, dest_dir: Path, files: list[str] | None = None) -> bool:
    kaggle_bin = shutil.which("kaggle")
    if kaggle_bin is None:
        return False
    print(f"[kaggle-download] Using kaggle CLI: {kaggle_bin}", flush=True)
    if files:
        for fname in files:
            cmd = [
                kaggle_bin,
                "datasets",
                "download",
                "-d",
                slug,
                "-f",
                fname,
                "-p",
                str(dest_dir),
                "--unzip",
            ]
            subprocess.run(cmd, check=True)
        return True
    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        "-d",
        slug,
        "-p",
        str(dest_dir),
        "--unzip",
    ]
    subprocess.run(cmd, check=True)
    return True


def _download_via_kagglehub(slug: str, dest_dir: Path) -> bool:
    try:
        import kagglehub  # type: ignore[import-not-found]
    except ImportError:
        return False
    print("[kaggle-download] Using kagglehub Python package", flush=True)
    cached_path = Path(kagglehub.dataset_download(slug))
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cached_path, dest_dir, dirs_exist_ok=True)
    return True


def _download_via_stdlib_http(slug: str, dest_dir: Path, creds: tuple[str, str]) -> None:
    """Download dataset ZIP via Kaggle REST API using only Python stdlib."""
    owner_dataset = slug.strip("/")
    url = f"https://www.kaggle.com/api/v1/datasets/download/{owner_dataset}"
    token = base64.b64encode(f"{creds[0]}:{creds[1]}".encode()).decode("ascii")
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Basic {token}",
            "User-Agent": "cfd-torch-labs-downloader/1.0",
        },
    )

    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dest_dir / f"{owner_dataset.replace('/', '_')}.zip"
    print(f"[kaggle-download] Streaming from Kaggle REST API to {archive_path}...", flush=True)

    try:
        with urllib.request.urlopen(req, timeout=120) as resp, archive_path.open("wb") as out_fh:
            total_bytes = 0
            chunk_size = 1024 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_fh.write(chunk)
                total_bytes += len(chunk)
                if total_bytes % (50 * chunk_size) == 0:
                    print(f"  downloaded {total_bytes / (1024**2):.0f} MiB...", flush=True)
    except urllib.error.HTTPError as exc:
        if archive_path.exists():
            archive_path.unlink()
        raise RuntimeError(
            f"Kaggle API returned HTTP {exc.code} for {slug!r}. "
            "Verify your Kaggle credentials and that you accepted the dataset terms on kaggle.com."
        ) from exc

    print(f"[kaggle-download] Extracting {archive_path.name}...", flush=True)
    n_files = safe_extract_zip(archive_path, dest_dir)
    archive_path.unlink()
    print(f"[kaggle-download] Extracted {n_files} entries into {dest_dir}", flush=True)


def write_dataset_manifest(slug: str, dest_dir: Path) -> Path:
    """Record a lightweight provenance manifest inside the git-ignored raw data folder."""
    files = [p for p in dest_dir.rglob("*") if p.is_file() and p.name != "manifest.json"]
    total_bytes = sum(p.stat().st_size for p in files)
    manifest: dict[str, Any] = {
        "slug": slug,
        "downloaded_utc": datetime.now(UTC).isoformat(),
        "host_os": platform.system(),
        "file_count": len(files),
        "total_bytes": total_bytes,
    }
    manifest_path = dest_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def download_dataset(
    slug: str,
    dest_dir: Path,
    force: bool = False,
    dry_run: bool = False,
    files: list[str] | None = None,
) -> Path:
    """Download and extract a Kaggle dataset cross-platform into ``dest_dir``."""
    manifest_path = dest_dir / "manifest.json"
    if manifest_path.exists() and not force:
        print(
            f"[kaggle-download] Dataset already present at {dest_dir} "
            "(use --force to re-download).",
            flush=True,
        )
        return dest_dir

    creds = resolve_kaggle_credentials()
    cli_auth = has_kaggle_cli_auth()
    if dry_run:
        print(
            f"[kaggle-download] DRY RUN | slug={slug} | dest={dest_dir} | "
            f"files={files} | credentials_found={creds is not None or cli_auth}",
            flush=True,
        )
        return dest_dir

    if creds is None and not cli_auth:
        raise RuntimeError(
            "Kaggle credentials not found. Configure Kaggle CLI 2.x (~/.kaggle/access_token or "
            "KAGGLE_API_TOKEN), or set KAGGLE_USERNAME/KAGGLE_KEY / ~/.kaggle/kaggle.json."
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    used_external = _download_via_cli(slug, dest_dir, files=files) or _download_via_kagglehub(
        slug, dest_dir
    )
    if not used_external:
        if creds is None:
            raise RuntimeError(
                "Install the official `kaggle` CLI to use Kaggle 2.x access_token authentication, "
                "or provide legacy KAGGLE_USERNAME/KAGGLE_KEY for the stdlib HTTP fallback."
            )
        _download_via_stdlib_http(slug, dest_dir, creds)

    write_dataset_manifest(slug, dest_dir)
    print(f"[kaggle-download] Ready at {dest_dir}", flush=True)
    return dest_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-platform Kaggle CFD dataset downloader (Windows / Linux / macOS)."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List curated datasets in the catalog and exit.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=tuple(KAGGLE_DATASET_CATALOG.keys()),
        help="Curated dataset key from catalog.",
    )
    parser.add_argument(
        "--slug",
        type=str,
        default=None,
        help="Custom Kaggle dataset slug 'owner/dataset-name' (overrides --dataset).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination folder (defaults to catalog subdir under data/raw/).",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Optional selective file list to download via `kaggle datasets download -f <file>`.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Download the full Kaggle archive instead of curated CSV files (for mcconkey-turbulence).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if manifest exists.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and credentials without downloading.",
    )
    parser.add_argument(
        "--prepare-duct",
        action="store_true",
        help="After downloading mcconkey-turbulence, run scripts/prepare_mcconkey_duct.py automatically.",
    )
    parser.add_argument(
        "--rans-model",
        type=str,
        default="komegasst",
        help="RANS model folder passed to prepare_mcconkey_duct.py when --prepare-duct is set.",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed/square_duct",
        help="Processed output folder when --prepare-duct is set.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.list:
        print("Available curated Kaggle CFD datasets:\n")
        for spec in KAGGLE_DATASET_CATALOG.values():
            print(f"  - {spec.key}")
            print(f"      slug:        {spec.slug}")
            print(f"      default_dir: {spec.default_subdir}")
            print(f"      citation:    {spec.citation}")
            print(f"      description: {spec.description}\n")
        return

    if args.slug:
        slug = args.slug
        dest_dir = Path(args.output_dir or f"data/raw/{slug.split('/')[-1]}")
    elif args.dataset:
        spec = KAGGLE_DATASET_CATALOG[args.dataset]
        slug = spec.slug
        dest_dir = Path(args.output_dir or spec.default_subdir)
    else:
        raise SystemExit("Specify --dataset <name>, --slug <owner/name>, or --list.")

    selected_files = args.files
    if selected_files is None and args.dataset == "mcconkey-turbulence" and not args.full:
        selected_files = ["REF.csv", f"{args.rans_model}.csv"]

    download_dataset(
        slug=slug,
        dest_dir=dest_dir,
        force=args.force,
        dry_run=args.dry_run,
        files=selected_files,
    )

    if args.prepare_duct and not args.dry_run:
        prep_script = Path(__file__).resolve().parent / "prepare_mcconkey_duct.py"
        cmd = [
            sys.executable,
            str(prep_script),
            "--raw-dir",
            str(dest_dir),
            "--output-dir",
            str(Path(args.processed_dir)),
            "--rans-model",
            args.rans_model,
        ]
        print(f"[kaggle-download] Running preprocessing: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
