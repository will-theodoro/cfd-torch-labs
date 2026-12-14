"""Run cross-platform a priori TBNN inference directly on an OpenFOAM ASCII time directory.

Reads native OpenFOAM fields (``gradU``, ``k``, ``epsilon`` or ``omega``, and optionally
``gradp``, ``gradk``, ``U``), transposes ``fvc::grad(U)`` to the Pope/Ling convention,
evaluates a trained TBNN checkpoint, and writes native OpenFOAM ASCII output fields:
  - ``b_tbnn``   (volSymmTensorField, Reynolds stress anisotropy b_ij)
  - ``R_tbnn``   (volSymmTensorField, Reynolds stress tensor <u'_i u'_j>)
  - ``nut_tbnn`` (volScalarField, effective eddy viscosity max(-g^(1), 0) * k^2 / epsilon)

Usage (identical on Windows, Linux, and macOS):
  uv run python scripts/openfoam/predict_openfoam_case.py --checkpoint outputs/runs/.../checkpoints/best.pt --time-dir case/1000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.turbulence_dataset import sanitize_standardize_std  # noqa: E402
from src.io.openfoam import (  # noqa: E402
    load_openfoam_time_directory,
    write_openfoam_scalar_field,
    write_openfoam_symm_tensor_field,
)
from src.physics.turbulence.kinematics import (  # noqa: E402
    decompose_velocity_gradient,
    effective_eddy_viscosity_from_g1,
    nondimensionalize_strain_rotation,
)
from src.physics.turbulence.pope_basis import (  # noqa: E402
    compute_pope_invariants,
    compute_pope_tensor_basis,
    normalize_invariants,
)
from src.physics.turbulence.realizability import (  # noqa: E402
    project_realizable,
    realizability_violation_rate,
    reynolds_stress_from_anisotropy,
)
from src.physics.turbulence.wu2018_invariants import (  # noqa: E402
    compute_wu2018_invariants,
    nondimensionalize_pressure_tke_gradients,
)
from src.pipelines.tbnn_config import tbnn_config_from_dict  # noqa: E402
from src.pipelines.tbnn_runner import build_tbnn_model  # noqa: E402
from src.utils.reproducibility import resolve_device, resolve_dtype  # noqa: E402


def predict_openfoam_time_dir(
    checkpoint_path: str | Path,
    time_dir: str | Path,
    output_dir: str | Path | None = None,
    transpose_grad_u: bool = True,
    device_str: str = "auto",
) -> dict[str, Any]:
    """Infer TBNN fields on an OpenFOAM ASCII time directory and write native OpenFOAM outputs."""
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"TBNN checkpoint not found: {ckpt}")

    tdir = Path(time_dir)
    out_dir = Path(output_dir) if output_dir is not None else tdir
    location = tdir.name

    device = resolve_device(device_str)
    payload = torch.load(ckpt, map_location=device, weights_only=True)
    cfg = tbnn_config_from_dict(payload["config"])
    feature_stats = payload["feature_stats"]
    dtype = resolve_dtype(cfg.training.dtype)

    fields = load_openfoam_time_directory(tdir, transpose_grad_u=transpose_grad_u)
    grad_u = torch.tensor(fields["grad_u"], dtype=torch.float64)
    k = torch.tensor(fields["k"], dtype=torch.float64)
    eps = torch.tensor(fields["epsilon"], dtype=torch.float64)

    s_t, r_t = decompose_velocity_gradient(grad_u, enforce_traceless_s=True)
    s_hat, r_hat = nondimensionalize_strain_rotation(
        s_t, r_t, k, eps, scaling=cfg.features.scaling, max_norm=cfg.features.max_norm
    )

    if cfg.features.invariant_set == "pope5":
        raw_inv = compute_pope_invariants(s_hat, r_hat)
    else:
        if "grad_p" not in fields or "grad_k" not in fields:
            raise FileNotFoundError(
                "Checkpoint uses Wu (2018) 47 invariants and requires 'gradp' and 'gradk' "
                f"files in {tdir}."
            )
        grad_p = torch.tensor(fields["grad_p"], dtype=torch.float64)
        grad_k = torch.tensor(fields["grad_k"], dtype=torch.float64)
        u_mean = (
            torch.tensor(fields["u_mean"], dtype=torch.float64) if "u_mean" in fields else None
        )
        a_p, a_k = nondimensionalize_pressure_tke_gradients(
            grad_p, grad_k, k, eps, u_mean=u_mean, grad_u=grad_u
        )
        raw_inv = compute_wu2018_invariants(s_hat, r_hat, a_p, a_k)

    inv_scaled = normalize_invariants(raw_inv, mode=cfg.features.invariant_norm)
    if cfg.features.standardize:
        mean = torch.tensor(feature_stats["mean"], dtype=torch.float64)
        std = sanitize_standardize_std(torch.tensor(feature_stats["std"], dtype=torch.float64))
        inv_scaled = (inv_scaled - mean) / std

    basis = compute_pope_tensor_basis(s_hat, r_hat)

    model = build_tbnn_model(cfg).to(device=device, dtype=dtype)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    with torch.no_grad():
        inv_d = inv_scaled.to(device=device, dtype=dtype)
        basis_d = basis.to(device=device, dtype=dtype)
        b_lin, b_nonlin, coeffs = model.predict_decomposed(inv_d, basis_d)
        b_raw = (b_lin + b_nonlin).cpu()
        g1 = coeffs[:, 0].cpu().numpy()

    raw_viol = realizability_violation_rate(b_raw)
    b_final = project_realizable(b_raw) if cfg.training.enforce_realizability_eval else b_raw
    final_viol = realizability_violation_rate(b_final)

    r_stress = reynolds_stress_from_anisotropy(b_final.double(), k).numpy()
    g1_t = torch.tensor(g1, dtype=torch.float64)
    nut_eff = effective_eddy_viscosity_from_g1(
        g1_t,
        grad_u,
        k,
        eps,
        scaling=cfg.features.scaling,
        max_norm=cfg.features.max_norm,
    ).numpy()

    b_path = write_openfoam_symm_tensor_field(
        b_final.numpy(),
        out_dir / "b_tbnn",
        object_name="b_tbnn",
        dimensions="[0 0 0 0 0 0 0]",
        location=location,
    )
    r_path = write_openfoam_symm_tensor_field(
        r_stress,
        out_dir / "R_tbnn",
        object_name="R_tbnn",
        dimensions="[0 2 -2 0 0 0 0]",
        location=location,
    )
    nut_path = write_openfoam_scalar_field(
        nut_eff,
        out_dir / "nut_tbnn",
        object_name="nut_tbnn",
        dimensions="[0 2 -1 0 0 0 0]",
        location=location,
    )

    print(
        f"[predict-openfoam] Cells={len(fields['k'])} | Model={cfg.model.name} "
        f"({cfg.features.invariant_set}) | Unrealizable (raw/final): "
        f"{raw_viol:.2%}/{final_viol:.2%}",
        flush=True,
    )
    print(f"[predict-openfoam] Wrote: {b_path}, {r_path}, {nut_path}", flush=True)

    return {
        "n_cells": int(len(fields["k"])),
        "raw_realizability_violation_rate": raw_viol,
        "final_realizability_violation_rate": final_viol,
        "b_tbnn_path": str(b_path),
        "R_tbnn_path": str(r_path),
        "nut_tbnn_path": str(nut_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a priori TBNN inference on an OpenFOAM ASCII time directory."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to TBNN checkpoint (.pt).")
    parser.add_argument(
        "--time-dir",
        type=str,
        required=True,
        help="OpenFOAM ASCII time directory containing gradU, k, and epsilon/omega.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination directory for b_tbnn, R_tbnn, and nut_tbnn (defaults to --time-dir).",
    )
    parser.add_argument(
        "--no-transpose",
        action="store_true",
        help="Do not transpose gradU (use if gradU is already in Pope/Ling dU_i/dx_j layout).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    predict_openfoam_time_dir(
        checkpoint_path=args.checkpoint,
        time_dir=args.time_dir,
        output_dir=args.output_dir,
        transpose_grad_u=not args.no_transpose,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
