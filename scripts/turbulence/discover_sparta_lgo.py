"""Phase 2: Discover sparse symbolic SpaRTA + k-corrective R_k closures on McConkey DNS splits.

Uses the exact physical splits from:
  - configs/dataset/mcconkey_lgo_periodic_hills.yaml (100% unseen Periodic Hills LGO)
  - configs/dataset/mcconkey_duct.yaml               (unseen Square Duct Re=2000 Leave-Re-Out)

Selects STLSQ sparsity thresholds strictly on the validation split (zero test leakage),
reports held-out Frobenius RMSE, R^2(b_ij), R^2(r_k), active term counts, and symbolic formulas,
and exports compact JSON ABI v1.1 + C++17 headers for live 3D OpenFOAM validation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.models.turbulence.sparta2020 import SpaRTAClosure
from src.physics.turbulence.frozen_rans import compute_frozen_rans_rk_target
from src.physics.turbulence.kinematics import (
    compute_boussinesq_anisotropy,
    decompose_velocity_gradient,
    nondimensionalize_strain_rotation,
)
from src.physics.turbulence.pope_basis import (
    compute_pope_invariants,
    compute_pope_tensor_basis,
    normalize_invariants,
)
from src.physics.turbulence.realizability import realizability_violation_rate

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_split(
    file_list: list[str],
    *,
    scaling: str = "wu2018",
    invariant_norm: str = "signed_log",
) -> dict[str, torch.Tensor]:
    grad_u_l, k_l, eps_l, om_l, k_ref_l, b_ref_l, nut_l = [], [], [], [], [], [], []
    for rel in file_list:
        d = np.load(REPO_ROOT / rel)
        grad_u_l.append(torch.from_numpy(d["grad_u"].astype(np.float64)))
        k_l.append(torch.from_numpy(d["k"].astype(np.float64)))
        eps_l.append(torch.from_numpy(d["epsilon"].astype(np.float64)))
        om_l.append(torch.from_numpy(d["omega"].astype(np.float64)))
        k_ref_l.append(torch.from_numpy(d["k_ref"].astype(np.float64)))
        b_ref_l.append(torch.from_numpy(d["b_ref"].astype(np.float64)))
        nut_l.append(torch.from_numpy(d["nut_rans"].astype(np.float64)))

    grad_u = torch.cat(grad_u_l, dim=0)
    k = torch.cat(k_l, dim=0)
    eps = torch.cat(eps_l, dim=0)
    omega = torch.cat(om_l, dim=0)
    k_ref = torch.cat(k_ref_l, dim=0)
    b_ref = torch.cat(b_ref_l, dim=0)
    nut = torch.cat(nut_l, dim=0)

    s, r = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    sh, rh = nondimensionalize_strain_rotation(s, r, k, eps, scaling=scaling)
    inv = normalize_invariants(compute_pope_invariants(sh, rh), mode=invariant_norm)
    basis = compute_pope_tensor_basis(sh, rh)
    r_k, _ = compute_frozen_rans_rk_target(
        grad_u,
        k,
        k_ref,
        omega,
        b_dns=b_ref,
        nut_rans=nut,
        mode="k_deficit_ratio",
    )
    b_bouss = compute_boussinesq_anisotropy(grad_u, k, eps, c_mu=0.09)

    return {
        "inv": inv,
        "basis": basis,
        "b_ref": b_ref,
        "b_bouss": b_bouss,
        "r_k": r_k,
        "k": k,
        "omega": omega,
    }


def _eval_metrics(model: SpaRTAClosure, split: dict[str, torch.Tensor]) -> dict[str, float]:
    with torch.no_grad():
        b_pred = model(split["inv"], split["basis"], enforce_realizability=True)
        b_ref = split["b_ref"]
        # Frobenius RMSE matching benchmark_suite.py / duct_anisotropy.py: sqrt(mean(||b - b_ref||_F^2))
        frob_rmse = float(torch.sqrt(torch.mean(torch.sum((b_pred - b_ref) ** 2, dim=(-2, -1)))).item())
        comp_rmse = float(torch.sqrt(torch.mean((b_pred - b_ref) ** 2)).item())
        ss_res = float(torch.sum((b_pred - b_ref) ** 2).item())
        ss_tot = float(torch.sum((b_ref - b_ref.mean(dim=0, keepdim=True)) ** 2).item())
        r2_b = 1.0 - ss_res / max(ss_tot, 1.0e-15)
        viol = float(realizability_violation_rate(b_pred))

        rk_pred = model.predict_rk_dimless(split["inv"], clamp=True)
        rk_ref = split["r_k"]
        rk_rmse = float(torch.sqrt(torch.mean((rk_pred - rk_ref) ** 2)).item())
        rk_ss_res = float(torch.sum((rk_pred - rk_ref) ** 2).item())
        rk_ss_tot = float(torch.sum((rk_ref - rk_ref.mean()) ** 2).item())
        r2_rk = 1.0 - rk_ss_res / max(rk_ss_tot, 1.0e-15)

        b_bouss = split["b_bouss"]
        bouss_frob_rmse = float(
            torch.sqrt(torch.mean(torch.sum((b_bouss - b_ref) ** 2, dim=(-2, -1)))).item()
        )
    return {
        "frob_rmse": frob_rmse,
        "comp_rmse": comp_rmse,
        "r2_b": r2_b,
        "viol_rate": viol,
        "rk_rmse": rk_rmse,
        "r2_rk": r2_rk,
        "bouss_frob_rmse": bouss_frob_rmse,
    }


def run_benchmark(
    label: str,
    dataset_yaml: Path,
    export_dir: Path,
    *,
    poly_degree: int = 2,
    max_poly_invariants: int = 2,
    basis_indices: tuple[int, ...] = (0, 1, 2, 3),
) -> dict[str, Any]:
    cfg = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    tr = _load_split(cfg["train_files"])
    va = _load_split(cfg["val_files"])
    te = _load_split(cfg["test_files"])

    # Sweep sparsity thresholds strictly on VALIDATION split (Schmelzer 2020 compact (I1, I2) library)
    # Use a gentle parsimony tie-breaker (0.5% per active term) to prefer compact symbolic closures
    thresholds = (1.0e-2, 2.5e-2, 5.0e-2, 1.0e-1, 1.5e-1, 2.5e-1)
    best_b_thresh = thresholds[0]
    best_b_score = float("inf")
    for th in thresholds:
        m = SpaRTAClosure(
            n_invariants=5,
            n_basis=10,
            poly_degree=poly_degree,
            max_poly_invariants=max_poly_invariants,
            basis_indices=basis_indices,
            c_mu_anchor=0.0,
        )
        m.fit_anisotropy(tr["inv"], tr["basis"], tr["b_ref"], threshold=th, ridge_alpha=2.0e-2)
        val_m = _eval_metrics(m, va)
        n_act = int((m.anisotropy_coeffs.abs() > 1.0e-12).sum().item())
        score = val_m["frob_rmse"] * (1.0 + 0.005 * n_act)
        if n_act > 0 and score < best_b_score:
            best_b_score = score
            best_b_thresh = th

    best_rk_thresh = thresholds[0]
    best_rk_score = float("inf")
    for th in thresholds:
        m = SpaRTAClosure(
            n_invariants=5,
            n_basis=10,
            poly_degree=poly_degree,
            max_poly_invariants=max_poly_invariants,
            basis_indices=basis_indices,
            c_mu_anchor=0.0,
        )
        m.fit_tke_residual(tr["inv"], tr["r_k"], threshold=th, ridge_alpha=2.0e-2)
        val_m = _eval_metrics(m, va)
        n_act = int((m.rk_coeffs.abs() > 1.0e-12).sum().item())
        score = val_m["rk_rmse"] * (1.0 + 0.01 * n_act)
        if n_act > 0 and score < best_rk_score:
            best_rk_score = score
            best_rk_thresh = th

    final_model = SpaRTAClosure(
        n_invariants=5,
        n_basis=10,
        poly_degree=poly_degree,
        max_poly_invariants=max_poly_invariants,
        basis_indices=basis_indices,
        c_mu_anchor=0.0,
    )
    summary = final_model.fit(
        tr["inv"],
        tr["basis"],
        tr["b_ref"],
        tr["r_k"],
        threshold_b=best_b_thresh,
        threshold_rk=best_rk_thresh,
        ridge_alpha=2.0e-2,
    )
    val_metrics = _eval_metrics(final_model, va)
    test_metrics = _eval_metrics(final_model, te)
    sym = final_model.to_symbolic_expressions()

    export_dir.mkdir(parents=True, exist_ok=True)
    json_path = final_model.export_sparta_json(
        export_dir / "tbnn_weights.json",
        scaling="wu2018",
        invariant_norm="signed_log",
        expect_openfoam_grad=True,
    )
    cpp_path = final_model.export_cpp_header(
        export_dir / "sparta_closure.H",
        namespace=f"sparta_{label}",
    )

    print(f"\n=== SpaRTA Phase 2 Discovery: {label} ===")
    print(f"  Cells: train={len(tr['k']):,}, val={len(va['k']):,}, test={len(te['k']):,}")
    print(
        f"  Selected thresholds (val): tau_b={best_b_thresh:.3g}, tau_rk={best_rk_thresh:.3g} | "
        f"active terms: b={summary.n_active_b}/{summary.total_candidates_b}, "
        f"R_k={summary.n_active_rk}/{summary.total_candidates_rk}"
    )
    print(
        f"  Test b_ij: SpaRTA Frob RMSE={test_metrics['frob_rmse']:.4f} "
        f"(Boussinesq={test_metrics['bouss_frob_rmse']:.4f}), "
        f"R^2(b)={test_metrics['r2_b']:.4f}, viol={100 * test_metrics['viol_rate']:.2f}%"
    )
    print(
        f"  Test r_k : RMSE={test_metrics['rk_rmse']:.5f}, R^2(r_k)={test_metrics['r2_rk']:.4f}"
    )
    print(f"  Symbolic b  : {sym['anisotropy_text']}")
    print(f"  Symbolic R_k: {sym['rk_text']}")
    print(f"  Exported    : {json_path} & {cpp_path}")

    return {
        "label": label,
        "n_train": int(len(tr["k"])),
        "n_val": int(len(va["k"])),
        "n_test": int(len(te["k"])),
        "threshold_b": best_b_thresh,
        "threshold_rk": best_rk_thresh,
        "n_active_b": summary.n_active_b,
        "n_active_rk": summary.n_active_rk,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "symbolic": sym,
    }


def main() -> None:
    out_root = REPO_ROOT / "outputs" / "exports" / "sparta_v1"
    results = {}
    results["periodic_hills_lgo"] = run_benchmark(
        "periodic_hills_lgo",
        REPO_ROOT / "configs" / "dataset" / "mcconkey_lgo_periodic_hills.yaml",
        out_root / "periodic_hills_lgo",
    )
    results["square_duct_re2000"] = run_benchmark(
        "square_duct_re2000",
        REPO_ROOT / "configs" / "dataset" / "mcconkey_duct.yaml",
        out_root / "square_duct_re2000",
    )
    summary_path = out_root / "sparta_lgo_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {summary_path}")


if __name__ == "__main__":
    main()
