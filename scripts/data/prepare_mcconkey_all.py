"""Convert all flow families in McConkey et al. (2021) CSV pairs into normalized .npz cases.

Supports all 6 flow families bundled in ``komegasst.csv`` + ``REF.csv`` from
https://www.kaggle.com/datasets/ryleymcconkey/ml-turbulence-dataset (CC BY 4.0):
  1. ``square_duct``                  (16 cases, Re=1100..3500, Prandtl 2nd-kind vortices)
  2. ``periodic_hills``               (5 cases, alpha=0.5..1.5, massive separation & reattachment)
  3. ``parametric_bumps``             (5 cases, h=20..42, adverse pressure gradient & separation)
  4. ``converging_diverging_channel`` (2 cases, Re=12600 & 20580, acceleration + diffuser sep.)
  5. ``curved_backward_facing_step``  (1 case, Re=13700, streamline curvature + recirculation)
  6. ``flat_plate``                   (9 cases, Re_theta=1000..4060, ZPG boundary layer)

Each ``.npz`` stores RANS inputs (``grad_u``, ``u_mean``, ``k``, ``epsilon``, ``omega``,
``nut_rans``, ``grad_p``, ``grad_k``, ``wall_dist``, ``coords``) and DNS/LES reference targets
(``b_ref``, ``k_ref``, ``u_ref``) plus ``geometry``, ``reynolds``, ``name``, and (for square duct)
``grid_shape``.

Usage:
  uv run python scripts/data/prepare_mcconkey_all.py \
      --raw-dir data/raw/mcconkey \
      --output-dir data/processed \
      --rans-model komegasst
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _safe_float(val: str) -> float:
    s = val.strip()
    return float("nan") if not s else float(s)


_PARAMETRIC_BUMP_RE_H: dict[int, float] = {
    # Matai & Durbin (2019, JFM 866) / McConkey et al. (2021, Sci. Data 8) bump-height Re_h
    20: 13260.0,
    26: 17240.0,
    31: 20560.0,
    38: 25200.0,
    42: 27850.0,
}


def classify_mcconkey_case(case_name: str) -> tuple[str, float, str]:
    """Map an official McConkey ``Case`` identifier to ``(geometry, reynolds, file_stem)``.

    Note on dataset provenance:
        McConkey, Yee & Lien (2021, Scientific Data 8:255) originally introduced 29 cases across
        5 flow families (square duct, periodic hills, parametric bumps, converging-diverging
        channel, curved backward-facing step). The curated Kaggle release adds 9 zero-pressure-
        gradient flat-plate boundary-layer cases (``fp_*``) used in McConkey et al. (2024,
        arXiv:2406.11603), bringing the total to 38 cases across 6 families.
    """
    m = re.match(r"^squareDuctAve_Re_(\d+(?:\.\d+)?)$", case_name)
    if m:
        re_val = float(m.group(1))
        return "square_duct", re_val, f"duct_Re{int(re_val)}"

    m = re.match(r"^case_(\d+)p(\d+)$", case_name)
    if m:
        return "periodic_hills", 5600.0, f"phll_{case_name}"

    m = re.match(r"^h(\d+)$", case_name)
    if m:
        h_mm = int(m.group(1))
        re_h = _PARAMETRIC_BUMP_RE_H.get(h_mm, float(round(663.0 * h_mm)))
        return "parametric_bumps", re_h, f"bump_{case_name}"

    m = re.match(r"^convdiv(\d+)$", case_name)
    if m:
        return "converging_diverging_channel", float(m.group(1)), case_name

    m = re.match(r"^cbfs(\d+)$", case_name)
    if m:
        return "curved_backward_facing_step", float(m.group(1)), case_name

    m = re.match(r"^fp_(\d+)$", case_name)
    if m:
        return "flat_plate", float(m.group(1)), case_name

    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", case_name).strip("_")
    return "other", 1000.0, safe_stem or "case"


def _infer_square_duct_grid(coords: np.ndarray) -> tuple[np.ndarray, tuple[int, int] | None]:
    """Sort square-duct cross-sectional points by (y, z) and infer (ny, nz) if structured."""
    n_pts = coords.shape[0]
    side = int(round(np.sqrt(n_pts)))
    if side * side != n_pts:
        return np.arange(n_pts), None
    yz = coords[:, 1:3] if coords.shape[1] >= 3 else coords[:, :2]
    y_round = np.round(yz[:, 0], decimals=6)
    z_round = np.round(yz[:, 1], decimals=6)
    order = np.lexsort((z_round, y_round))
    return order, (side, side)


def convert_mcconkey_all_geometries(
    raw_dir: str | Path,
    output_dir: str | Path,
    rans_model: str = "komegasst",
    geometries: set[str] | None = None,
) -> dict[str, list[Path]]:
    """Stream official McConkey CSV pair and save normalized ``.npz`` files per geometry."""
    raw_path = Path(raw_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rans_csv = raw_path / f"{rans_model}.csv"
    ref_csv = raw_path / "REF.csv"
    if not rans_csv.exists():
        raise FileNotFoundError(f"RANS CSV not found: {rans_csv}")
    if not ref_csv.exists():
        raise FileNotFoundError(f"Reference DNS/LES CSV not found: {ref_csv}")

    p = f"{rans_model}_"
    grad_u_cols = [f"{p}gradU_{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)]
    u_cols = [f"{p}U_1", f"{p}U_2", f"{p}U_3"]
    gp_cols = [f"{p}gradp_1", f"{p}gradp_2", f"{p}gradp_3"]
    gk_cols = [f"{p}gradk_1", f"{p}gradk_2", f"{p}gradk_3"]
    c_cols = [f"{p}C_1", f"{p}C_2", f"{p}C_3"]
    b_ref_cols = ["REF_b_11", "REF_b_12", "REF_b_13", "REF_b_22", "REF_b_23", "REF_b_33"]
    u_ref_cols = ["REF_U_1", "REF_U_2", "REF_U_3"]

    buckets: dict[str, dict[str, list[Any]]] = defaultdict(
        lambda: {
            "grad_u": [],
            "u_mean": [],
            "k": [],
            "epsilon": [],
            "omega": [],
            "nut_rans": [],
            "grad_p": [],
            "grad_k": [],
            "wall_dist": [],
            "coords": [],
            "b_ref": [],
            "k_ref": [],
            "u_ref": [],
        }
    )

    with (
        rans_csv.open("r", encoding="utf-8", newline="") as f_rans,
        ref_csv.open("r", encoding="utf-8", newline="") as f_ref,
    ):
        r_rans = csv.reader(f_rans)
        r_ref = csv.reader(f_ref)
        hdr_rans = next(r_rans)
        hdr_ref = next(r_ref)

        idx_r = {name: i for i, name in enumerate(hdr_rans)}
        idx_f = {name: i for i, name in enumerate(hdr_ref)}

        case_i_r = idx_r["Case"]
        case_i_f = idx_f["Case"]
        gu_idx = [idx_r[c] for c in grad_u_cols]
        u_idx = [idx_r[c] for c in u_cols]
        k_i = idx_r[f"{p}k"]
        eps_i = idx_r[f"{p}epsilon"]
        omega_i = idx_r.get(f"{p}omega")
        nut_i = idx_r.get(f"{p}nut")
        gp_idx = [idx_r[c] for c in gp_cols] if all(c in idx_r for c in gp_cols) else None
        gk_idx = [idx_r[c] for c in gk_cols] if all(c in idx_r for c in gk_cols) else None
        wd_i = idx_r.get(f"{p}wallDistance")
        c_idx = [idx_r[c] for c in c_cols] if all(c in idx_r for c in c_cols) else None

        b_idx = [idx_f[c] for c in b_ref_cols]
        k_ref_i = idx_f.get("REF_k")
        u_ref_idx = [idx_f[c] for c in u_ref_cols] if all(c in idx_f for c in u_ref_cols) else None

        for row_r, row_f in zip(r_rans, r_ref, strict=True):
            cname = row_r[case_i_r]
            if cname != row_f[case_i_f]:
                raise ValueError(
                    f"Row misalignment between {rans_csv.name} ({cname}) and REF.csv ({row_f[case_i_f]})."
                )
            geom, _, _ = classify_mcconkey_case(cname)
            if geometries is not None and geom not in geometries:
                continue

            b = buckets[cname]
            b["grad_u"].append([_safe_float(row_r[i]) for i in gu_idx])
            b["u_mean"].append([_safe_float(row_r[i]) for i in u_idx])
            b["k"].append(_safe_float(row_r[k_i]))
            b["epsilon"].append(_safe_float(row_r[eps_i]))
            if omega_i is not None:
                b["omega"].append(_safe_float(row_r[omega_i]))
            if nut_i is not None:
                b["nut_rans"].append(_safe_float(row_r[nut_i]))
            if gp_idx is not None:
                b["grad_p"].append([_safe_float(row_r[i]) for i in gp_idx])
            if gk_idx is not None:
                b["grad_k"].append([_safe_float(row_r[i]) for i in gk_idx])
            if wd_i is not None:
                b["wall_dist"].append(_safe_float(row_r[wd_i]))
            if c_idx is not None:
                b["coords"].append([_safe_float(row_r[i]) for i in c_idx])

            b11, b12, b13, b22, b23, b33 = (_safe_float(row_f[i]) for i in b_idx)
            b["b_ref"].append([[b11, b12, b13], [b12, b22, b23], [b13, b23, b33]])
            if k_ref_i is not None:
                b["k_ref"].append(_safe_float(row_f[k_ref_i]))
            if u_ref_idx is not None:
                b["u_ref"].append([_safe_float(row_f[i]) for i in u_ref_idx])

    written_by_geom: dict[str, list[Path]] = defaultdict(list)
    manifest: dict[str, Any] = {"rans_model": rans_model, "geometries": {}}

    for cname in sorted(buckets):
        geom, re_val, stem = classify_mcconkey_case(cname)
        b = buckets[cname]
        n = len(b["k"])

        grad_u = np.asarray(b["grad_u"], dtype=np.float64).reshape(n, 3, 3)
        u_mean = np.asarray(b["u_mean"], dtype=np.float64).reshape(n, 3)
        k_arr = np.maximum(np.asarray(b["k"], dtype=np.float64), 1e-12)
        eps_arr = np.maximum(np.asarray(b["epsilon"], dtype=np.float64), 1e-12)
        b_ref = np.asarray(b["b_ref"], dtype=np.float64).reshape(n, 3, 3)
        # Enforce exact symmetry and zero trace on DNS anisotropy target
        b_ref = 0.5 * (b_ref + np.swapaxes(b_ref, -1, -2))
        trace = np.trace(b_ref, axis1=-2, axis2=-1)
        b_ref = b_ref - (trace[:, None, None] / 3.0) * np.eye(3, dtype=np.float64)[None, :, :]

        payload: dict[str, Any] = {
            "grad_u": grad_u,
            "u_mean": u_mean,
            "k": k_arr,
            "epsilon": eps_arr,
            "b_ref": b_ref,
            "reynolds": np.asarray(re_val, dtype=np.float64),
            "geometry": np.asarray(geom),
            "name": np.asarray(f"{geom}_{stem}"),
            "source_case": np.asarray(cname),
        }
        if b["omega"]:
            payload["omega"] = np.maximum(np.asarray(b["omega"], dtype=np.float64), 1e-12)
        if b["nut_rans"]:
            payload["nut_rans"] = np.maximum(np.asarray(b["nut_rans"], dtype=np.float64), 0.0)
        if b["grad_p"]:
            payload["grad_p"] = np.asarray(b["grad_p"], dtype=np.float64).reshape(n, 3)
        if b["grad_k"]:
            payload["grad_k"] = np.asarray(b["grad_k"], dtype=np.float64).reshape(n, 3)
        if b["wall_dist"]:
            payload["wall_dist"] = np.maximum(np.asarray(b["wall_dist"], dtype=np.float64), 0.0)
        if b["coords"]:
            payload["coords"] = np.asarray(b["coords"], dtype=np.float64).reshape(n, 3)
        if b["k_ref"]:
            payload["k_ref"] = np.maximum(np.asarray(b["k_ref"], dtype=np.float64), 1e-12)
        if b["u_ref"]:
            payload["u_ref"] = np.asarray(b["u_ref"], dtype=np.float64).reshape(n, 3)

        # Filter any non-finite rows cleanly (also require finite grad_p / grad_k / u_mean)
        finite_mask = (
            np.all(np.isfinite(grad_u), axis=(1, 2))
            & np.all(np.isfinite(b_ref), axis=(1, 2))
            & np.all(np.isfinite(u_mean), axis=1)
            & np.isfinite(k_arr)
            & np.isfinite(eps_arr)
        )
        if "grad_p" in payload:
            finite_mask &= np.all(np.isfinite(payload["grad_p"]), axis=1)
        if "grad_k" in payload:
            finite_mask &= np.all(np.isfinite(payload["grad_k"]), axis=1)
        if not np.all(finite_mask):
            dropped = int(np.sum(~finite_mask))
            print(f"  [warn] {cname}: dropped {dropped}/{n} rows with missing/non-finite fields")
            for key, arr in list(payload.items()):
                if isinstance(arr, np.ndarray) and arr.ndim >= 1 and arr.shape[0] == n:
                    payload[key] = arr[finite_mask]
            n = int(np.sum(finite_mask))
        if n == 0:
            print(f"  [warn] {cname}: skipped (0 valid finite cells)")
            continue

        # Preserve (y, z) structured grid ordering for square_duct cases
        if geom == "square_duct" and "coords" in payload:
            order, grid_shape = _infer_square_duct_grid(payload["coords"])
            if grid_shape is not None:
                for key, arr in list(payload.items()):
                    if isinstance(arr, np.ndarray) and arr.ndim >= 1 and arr.shape[0] == n:
                        payload[key] = arr[order]
                payload["grid_shape"] = np.asarray(grid_shape, dtype=np.int64)

        geom_dir = out_root / geom
        geom_dir.mkdir(parents=True, exist_ok=True)
        out_file = geom_dir / f"{stem}.npz"
        np.savez_compressed(out_file, **payload)
        written_by_geom[geom].append(out_file)
        manifest["geometries"].setdefault(geom, []).append(
            {"case": cname, "file": str(out_file.relative_to(out_root).as_posix()), "n_points": n}
        )

    (out_root / "mcconkey_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return dict(written_by_geom)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert all flow families in McConkey et al. (2021) CSV pairs into .npz archives."
    )
    parser.add_argument("--raw-dir", type=str, default="data/raw/mcconkey")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--rans-model", type=str, default="komegasst")
    parser.add_argument(
        "--geometries",
        nargs="*",
        default=None,
        help="Optional subset of geometry families to convert (default: all).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    geom_filter = set(args.geometries) if args.geometries else None
    written = convert_mcconkey_all_geometries(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        rans_model=args.rans_model,
        geometries=geom_filter,
    )
    total = sum(len(paths) for paths in written.values())
    print(f"[prepare_mcconkey_all] Converted {total} cases across {len(written)} geometries:")
    for geom, paths in sorted(written.items()):
        print(f"  - {geom}: {len(paths)} cases")


if __name__ == "__main__":
    main()
