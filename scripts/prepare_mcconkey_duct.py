"""Ingest and preprocess McConkey et al. (2021) Kaggle dataset into cfd-torch-labs .npz cases.

Reference dataset:
    R. McConkey, E. Yee, and F.-S. Lien, "A curated dataset for data-driven turbulence
    modelling", Scientific Data 8, 255 (2021).
    Kaggle: https://www.kaggle.com/datasets/ryleymcconkey/ml-turbulence-dataset

Supports both the official NumPy (.npy) directory structure:
    <raw_dir>/<rans_model>/<rans_model>_<CASE>_gradU.npy
    <raw_dir>/<rans_model>/<rans_model>_<CASE>_k.npy
    <raw_dir>/<rans_model>/<rans_model>_<CASE>_omega.npy   (or _epsilon.npy)
    <raw_dir>/<rans_model>/<rans_model>_<CASE>_gradp.npy   (optional, enables Wu 2018 47 inv)
    <raw_dir>/<rans_model>/<rans_model>_<CASE>_gradk.npy   (optional, enables Wu 2018 47 inv)
    <raw_dir>/<rans_model>/<rans_model>_<CASE>_U.npy       (optional)
    <raw_dir>/<rans_model>/<rans_model>_<CASE>_C.npy       (optional coordinates)
    <raw_dir>/labels/<CASE>_tau.npy                        (or <CASE>_b.npy)

and tabular CSV exports (``--format csv``).

Usage example (identical on Windows, Linux, and macOS):
    uv run python scripts/prepare_mcconkey_duct.py --raw-dir data/raw/mcconkey --output-dir data/processed/square_duct --rans-model komegasst
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.physics.turbulence.realizability import (  # noqa: E402
    anisotropy_from_reynolds_stress,
    realizability_violation_rate,
)

_C_MU = 0.09
_RE_PATTERN = re.compile(r"DUCT[_-]?(\d+)", re.IGNORECASE)


def _reshape_tensor_3x3(arr: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[1:] == (3, 3):
        return arr
    if arr.ndim == 2 and arr.shape[1] == 9:
        return arr.reshape(-1, 3, 3)
    if arr.ndim == 2 and arr.shape[1] == 6:
        # Symmetric Voigt order: (xx, xy, xz, yy, yz, zz) — standard OpenFOAM symmTensor
        n = arr.shape[0]
        mat = np.zeros((n, 3, 3), dtype=np.float64)
        mat[:, 0, 0] = arr[:, 0]
        mat[:, 0, 1] = mat[:, 1, 0] = arr[:, 1]
        mat[:, 0, 2] = mat[:, 2, 0] = arr[:, 2]
        mat[:, 1, 1] = arr[:, 3]
        mat[:, 1, 2] = mat[:, 2, 1] = arr[:, 4]
        mat[:, 2, 2] = arr[:, 5]
        return mat
    raise ValueError(f"Unsupported shape {arr.shape} for 3x3 tensor {name!r}.")


def _load_optional_vector(base_dir: Path, prefix: str, field: str) -> np.ndarray | None:
    single = base_dir / f"{prefix}_{field}.npy"
    if single.exists():
        arr = np.asarray(np.load(single), dtype=np.float64)
        return arr.reshape(-1, 3)
    xyz = [base_dir / f"{prefix}_{field}{ax}.npy" for ax in ("x", "y", "z")]
    if all(p.exists() for p in xyz):
        return np.stack([np.asarray(np.load(p), dtype=np.float64).ravel() for p in xyz], axis=-1)
    return None


def _infer_square_duct_grid(
    coords: np.ndarray | None,
    n_pts: int,
) -> tuple[np.ndarray | None, tuple[int, int] | None, np.ndarray | None]:
    """Identify 2D cross-section coordinates (y, z) and structured sort order if square grid."""
    if coords is None:
        return None, None, None
    c = np.asarray(coords, dtype=np.float64)
    if c.ndim == 2 and c.shape[1] == 3:
        # Pick the 2 axes with largest spatial spread (for duct along x, spread is in y and z)
        spreads = np.ptp(c, axis=0)
        axes = np.argsort(spreads)[-2:]
        axes.sort()
        c2 = c[:, axes]
    elif c.ndim == 2 and c.shape[1] == 2:
        c2 = c
    else:
        return None, None, None

    side = int(round(math.sqrt(n_pts)))
    if side * side == n_pts:
        # Lexicographic sort by (coord0, coord1) so reshaping to (side, side) is spatially structured
        order = np.lexsort((np.round(c2[:, 1], 7), np.round(c2[:, 0], 7)))
        return c2, (side, side), order
    return c2, None, None


def convert_npy_case(
    raw_dir: Path,
    rans_model: str,
    case_id: str,
    output_dir: Path,
    openfoam_grad: bool = False,
) -> Path:
    """Convert a single McConkey .npy case into a standardized .npz archive."""
    model_dir = raw_dir / rans_model
    labels_dir = raw_dir / "labels"
    prefix = f"{rans_model}_{case_id}"

    grad_u_path = model_dir / f"{prefix}_gradU.npy"
    if not grad_u_path.exists():
        # Fallback if gradU stored as 9 separate components
        comp_names = [f"gradU{a}{b}" for a in "xyz" for b in "xyz"]
        comp_paths = [model_dir / f"{prefix}_{c}.npy" for c in comp_names]
        if all(p.exists() for p in comp_paths):
            grad_u = np.stack(
                [np.asarray(np.load(p), dtype=np.float64).ravel() for p in comp_paths], axis=-1
            ).reshape(-1, 3, 3)
        else:
            raise FileNotFoundError(f"Could not find gradU for {prefix} in {model_dir}")
    else:
        grad_u = _reshape_tensor_3x3(np.load(grad_u_path), "gradU")

    if openfoam_grad:
        grad_u = np.swapaxes(grad_u, -1, -2)

    k = np.asarray(np.load(model_dir / f"{prefix}_k.npy"), dtype=np.float64).ravel()

    eps_path = model_dir / f"{prefix}_epsilon.npy"
    omega_path = model_dir / f"{prefix}_omega.npy"
    if eps_path.exists():
        epsilon = np.asarray(np.load(eps_path), dtype=np.float64).ravel()
    elif omega_path.exists():
        omega = np.asarray(np.load(omega_path), dtype=np.float64).ravel()
        epsilon = _C_MU * np.maximum(k, 1e-12) * np.maximum(omega, 1e-12)
    else:
        raise FileNotFoundError(
            f"Neither {eps_path.name} nor {omega_path.name} found in {model_dir}"
        )

    # Target DNS anisotropy b_ref (or compute from Reynolds stress tau)
    b_candidates = [
        labels_dir / f"{case_id}_b.npy",
        labels_dir / f"{case_id}_bij.npy",
        raw_dir / f"{case_id}_b.npy",
    ]
    tau_candidates = [
        labels_dir / f"{case_id}_tau.npy",
        labels_dir / f"{case_id}_R.npy",
        raw_dir / f"{case_id}_tau.npy",
    ]
    b_ref: np.ndarray | None = None
    for cand in b_candidates:
        if cand.exists():
            b_ref = _reshape_tensor_3x3(np.load(cand), cand.name)
            break
    if b_ref is None:
        for cand in tau_candidates:
            if cand.exists():
                tau = _reshape_tensor_3x3(np.load(cand), cand.name)
                b_ref = anisotropy_from_reynolds_stress(torch.tensor(tau)).numpy()
                break
    if b_ref is None:
        raise FileNotFoundError(f"Could not locate DNS target (b or tau) for {case_id}")

    grad_p = _load_optional_vector(model_dir, prefix, "gradp")
    grad_k = _load_optional_vector(model_dir, prefix, "gradk")
    u_mean = _load_optional_vector(model_dir, prefix, "U")
    coords_raw = _load_optional_vector(model_dir, prefix, "C")

    coords_2d, grid_shape, order = _infer_square_duct_grid(coords_raw, len(k))
    if order is not None:
        grad_u = grad_u[order]
        k = k[order]
        epsilon = epsilon[order]
        b_ref = b_ref[order]
        if grad_p is not None:
            grad_p = grad_p[order]
        if grad_k is not None:
            grad_k = grad_k[order]
        if u_mean is not None:
            u_mean = u_mean[order]
        if coords_2d is not None:
            coords_2d = coords_2d[order]

    match = _RE_PATTERN.search(case_id)
    reynolds = float(match.group(1)) if match else 0.0
    # In McConkey et al. (2021) square duct, Re is based on half-width H and U_b (nu = H*U_b/Re)
    nu = (1.0 / reynolds) if reynolds > 0 else 0.0

    payload: dict[str, np.ndarray] = {
        "name": np.array(f"{rans_model}_{case_id}"),
        "reynolds": np.array(reynolds, dtype=np.float64),
        "grad_u": grad_u,
        "k": k,
        "epsilon": epsilon,
        "b_ref": b_ref,
    }
    if nu > 0:
        payload["nu"] = np.array(nu, dtype=np.float64)
    if grad_p is not None:
        payload["grad_p"] = grad_p
    if grad_k is not None:
        payload["grad_k"] = grad_k
    if u_mean is not None:
        payload["u_mean"] = u_mean
    if coords_2d is not None:
        payload["coords"] = coords_2d
    if grid_shape is not None:
        payload["grid_shape"] = np.array(grid_shape, dtype=np.int64)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"duct_Re{int(reynolds)}.npz" if reynolds > 0 else f"{case_id}.npz"
    out_path = output_dir / out_name
    np.savez_compressed(out_path, **payload)

    viol = realizability_violation_rate(torch.tensor(b_ref))
    print(
        f"[prepare_mcconkey] Saved {out_path} | N={len(k)} | Re={reynolds:g} | "
        f"Wu47-ready={grad_p is not None and grad_k is not None} | "
        f"DNS unrealizable={viol:.4%}",
        flush=True,
    )
    return out_path


def convert_csv_case(
    csv_path: Path,
    output_dir: Path,
    reynolds: float | None = None,
    openfoam_grad: bool = False,
) -> Path:
    """Convert a McConkey tabular CSV file into a standardized .npz archive."""
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty CSV file: {csv_path}")

    cols = set(rows[0].keys())

    def col(name: str) -> np.ndarray:
        return np.array([float(r[name]) for r in rows], dtype=np.float64)

    # Detect gradU column naming (dUdx / gradU_xx / gradU00)
    grad_u = np.zeros((len(rows), 3, 3), dtype=np.float64)
    axes = ("x", "y", "z")
    for i, a in enumerate(axes):
        for j, b in enumerate(axes):
            candidates = (f"gradU_{a}{b}", f"gradU{a}{b}", f"dU{a}d{b}", f"grad_u_{i}{j}")
            found = next((c for c in candidates if c in cols), None)
            if found is None:
                raise KeyError(f"Missing velocity gradient column among {candidates} in {csv_path}")
            grad_u[:, i, j] = col(found)
    if openfoam_grad:
        grad_u = np.swapaxes(grad_u, -1, -2)

    k_col = next((c for c in ("k", "komegasst_k", "rans_k") if c in cols), None)
    if k_col is None:
        raise KeyError(f"Missing TKE column 'k' in {csv_path}")
    k = col(k_col)

    if "epsilon" in cols:
        epsilon = col("epsilon")
    elif "omega" in cols:
        epsilon = _C_MU * np.maximum(k, 1e-12) * np.maximum(col("omega"), 1e-12)
    else:
        raise KeyError(f"Neither 'epsilon' nor 'omega' column found in {csv_path}")

    # Target b_ref or tau
    b_ref = np.zeros((len(rows), 3, 3), dtype=np.float64)
    if all(f"b_{i}{j}" in cols for i in range(3) for j in range(i, 3)):
        for i in range(3):
            for j in range(i, 3):
                b_ref[:, i, j] = b_ref[:, j, i] = col(f"b_{i}{j}")
    elif all(f"tau_{a}{b}" in cols for idx_a, a in enumerate(axes) for b in axes[idx_a:]):
        tau = np.zeros((len(rows), 3, 3), dtype=np.float64)
        for i, a in enumerate(axes):
            for j in range(i, 3):
                tau[:, i, j] = tau[:, j, i] = col(f"tau_{a}{axes[j]}")
        b_ref = anisotropy_from_reynolds_stress(torch.tensor(tau)).numpy()
    else:
        raise KeyError(f"Could not find target columns (b_00..b_22 or tau_xx..tau_zz) in {csv_path}")

    payload: dict[str, np.ndarray] = {
        "name": np.array(csv_path.stem),
        "grad_u": grad_u,
        "k": k,
        "epsilon": epsilon,
        "b_ref": b_ref,
    }
    if all(f"gradp{a}" in cols for a in axes):
        payload["grad_p"] = np.stack([col(f"gradp{a}") for a in axes], axis=-1)
    if all(f"gradk{a}" in cols for a in axes):
        payload["grad_k"] = np.stack([col(f"gradk{a}") for a in axes], axis=-1)
    if all(f"U{a}" in cols for a in axes):
        payload["u_mean"] = np.stack([col(f"U{a}") for a in axes], axis=-1)

    match = _RE_PATTERN.search(csv_path.stem)
    re_val = float(reynolds) if reynolds is not None else (float(match.group(1)) if match else 0.0)
    payload["reynolds"] = np.array(re_val, dtype=np.float64)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{csv_path.stem}.npz"
    np.savez_compressed(out_path, **payload)
    return out_path


def discover_duct_cases(raw_dir: Path, rans_model: str) -> list[str]:
    """Find all DUCT_* case identifiers present under raw_dir / rans_model."""
    model_dir = raw_dir / rans_model
    if not model_dir.exists():
        raise FileNotFoundError(f"RANS model folder not found: {model_dir}")
    cases = set()
    prefix = f"{rans_model}_"
    for npy in model_dir.glob(f"{prefix}DUCT_*_k.npy"):
        stem = npy.stem[len(prefix) : -len("_k")]
        cases.add(stem)
    return sorted(cases)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert McConkey et al. (2021) Kaggle dataset into cfd-torch-labs .npz cases."
    )
    parser.add_argument("--raw-dir", type=str, required=True, help="Directory with extracted Kaggle files.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/square_duct",
        help="Destination folder for standardized .npz files.",
    )
    parser.add_argument(
        "--rans-model",
        type=str,
        default="komegasst",
        help="RANS closure folder name (e.g., komegasst, komega, kepsilonphitf).",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Explicit list of case IDs (e.g., DUCT_1100 DUCT_2000 DUCT_3500). Auto-discovers if omitted.",
    )
    parser.add_argument(
        "--openfoam-grad",
        action="store_true",
        help="Transpose gradU from OpenFOAM (dU_j/dx_i) to Pope/Ling (dU_i/dx_j) convention.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.output_dir)
    cases = args.cases or discover_duct_cases(raw_dir, args.rans_model)
    if not cases:
        raise SystemExit(f"No DUCT cases discovered in {raw_dir / args.rans_model}.")
    print(f"Found {len(cases)} cases: {cases}", flush=True)
    for case_id in cases:
        convert_npy_case(
            raw_dir=raw_dir,
            rans_model=args.rans_model,
            case_id=case_id,
            output_dir=out_dir,
            openfoam_grad=args.openfoam_grad,
        )


if __name__ == "__main__":
    main()
