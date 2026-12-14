"""Export trained TBNN checkpoints to TorchScript (LibTorch/OpenFOAM) and portable JSON (C/Rust).

Produces self-contained deployment artifacts with zero Python runtime dependency:
  1. ``tbnn_openfoam.pt``  — TorchScript module mapping raw OpenFOAM/Pope fields
     ``(grad_u, k, epsilon[, grad_p, grad_k])`` -> ``(b_total, b_linear, b_nonlinear)``
     with baked-in normalization stats, Pope/Wu invariants, and realizability projection.
  2. ``tbnn_weights.json`` — Portable JSON artifact (config, feature stats, layer weights/biases)
     ready for native C/C++ or Rust (PyO3/tract/ndarray) inference engines.

Usage (identical on Windows, Linux, and macOS):
  uv run python scripts/openfoam/export_tbnn_openfoam.py --checkpoint outputs/runs/.../checkpoints/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data.turbulence_dataset import sanitize_standardize_std  # noqa: E402
from src.physics.turbulence.kinematics import (  # noqa: E402
    decompose_velocity_gradient,
    from_openfoam_grad,
    nondimensionalize_strain_rotation,
)
from src.physics.turbulence.pope_basis import (  # noqa: E402
    compute_pope_invariants,
    compute_pope_tensor_basis,
    normalize_invariants,
)
from src.physics.turbulence.realizability import project_realizable  # noqa: E402
from src.physics.turbulence.wu2018_invariants import (  # noqa: E402
    compute_wu2018_invariants,
    nondimensionalize_pressure_tke_gradients,
)
from src.pipelines.tbnn_config import TBNNExperimentConfig, tbnn_config_from_dict  # noqa: E402
from src.pipelines.tbnn_runner import build_tbnn_model  # noqa: E402


class OpenFOAMTBNNWrapper(nn.Module):
    """Self-contained TorchScript-traceable inference module for LibTorch / OpenFOAM C++."""

    def __init__(
        self,
        model: nn.Module,
        cfg: TBNNExperimentConfig,
        feature_stats: dict[str, Any],
        expect_openfoam_grad: bool = True,
        enforce_realizability: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.scaling = cfg.features.scaling
        self.invariant_set = cfg.features.invariant_set
        self.invariant_norm = cfg.features.invariant_norm
        self.max_norm = cfg.features.max_norm
        self.standardize = cfg.features.standardize
        self.expect_openfoam_grad = expect_openfoam_grad
        self.enforce_realizability = enforce_realizability

        self.register_buffer("inv_mean", torch.tensor(feature_stats["mean"], dtype=torch.float64))
        self.register_buffer(
            "inv_std",
            sanitize_standardize_std(torch.tensor(feature_stats["std"], dtype=torch.float64)),
        )

    def _compute_outputs(
        self,
        grad_u: torch.Tensor,
        k: torch.Tensor,
        epsilon: torch.Tensor,
        grad_p: torch.Tensor | None = None,
        grad_k: torch.Tensor | None = None,
        u_mean: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_dtype = grad_u.dtype
        g_u_in = grad_u.to(torch.float64)
        k_in = k.to(torch.float64)
        eps_in = epsilon.to(torch.float64)

        g_u = from_openfoam_grad(g_u_in) if self.expect_openfoam_grad else g_u_in
        s_t, r_t = decompose_velocity_gradient(g_u, enforce_traceless_s=True)
        s_hat, r_hat = nondimensionalize_strain_rotation(
            s_t, r_t, k_in, eps_in, scaling=self.scaling, max_norm=self.max_norm
        )

        if self.invariant_set == "pope5":
            raw_inv = compute_pope_invariants(s_hat, r_hat)
        else:
            assert grad_p is not None and grad_k is not None
            gp_in = grad_p.to(torch.float64)
            gk_in = grad_k.to(torch.float64)
            u_in = u_mean.to(torch.float64) if u_mean is not None else None
            a_p, a_k = nondimensionalize_pressure_tke_gradients(
                gp_in, gk_in, k_in, eps_in, u_mean=u_in, grad_u=g_u
            )
            raw_inv = compute_wu2018_invariants(s_hat, r_hat, a_p, a_k)

        inv_scaled = normalize_invariants(raw_inv, mode=self.invariant_norm)
        if self.standardize:
            inv_scaled = (inv_scaled - self.inv_mean) / self.inv_std

        basis = compute_pope_tensor_basis(s_hat, r_hat)
        model_dtype = next(self.model.parameters()).dtype if list(self.model.parameters()) else out_dtype
        b_lin, b_nonlin, _ = self.model.predict_decomposed(
            inv_scaled.to(model_dtype), basis.to(model_dtype)
        )
        b_total = b_lin + b_nonlin
        if self.enforce_realizability:
            b_total = project_realizable(b_total)
        return b_total.to(out_dtype), b_lin.to(out_dtype), b_nonlin.to(out_dtype)

    def forward(
        self,
        grad_u: torch.Tensor,
        k: torch.Tensor,
        epsilon: torch.Tensor,
        grad_p: torch.Tensor | None = None,
        grad_k: torch.Tensor | None = None,
        u_mean: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._compute_outputs(
            grad_u, k, epsilon, grad_p=grad_p, grad_k=grad_k, u_mean=u_mean
        )


def export_tbnn_checkpoint(
    checkpoint_path: str | Path,
    output_dir: str | Path | None = None,
    expect_openfoam_grad: bool = True,
) -> tuple[Path, Path]:
    """Export a TBNN checkpoint to TorchScript (.pt) and portable JSON weights (.json)."""
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = tbnn_config_from_dict(payload["config"])
    feature_stats = payload["feature_stats"]

    export_dtype = torch.float64 if cfg.training.dtype == "float64" else torch.float32
    model = build_tbnn_model(cfg).to(device="cpu", dtype=export_dtype)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    out_dir = Path(output_dir) if output_dir is not None else ckpt.parent.parent / "export_openfoam"
    out_dir.mkdir(parents=True, exist_ok=True)

    wrapper = OpenFOAMTBNNWrapper(
        model=model,
        cfg=cfg,
        feature_stats=feature_stats,
        expect_openfoam_grad=expect_openfoam_grad,
        enforce_realizability=cfg.training.enforce_realizability_eval,
    )
    wrapper.eval()

    # Trace on dummy batch for TorchScript LibTorch deployment
    dummy_n = 8
    dummy_grad_u = torch.randn((dummy_n, 3, 3), dtype=export_dtype)
    dummy_k = torch.full((dummy_n,), 0.05, dtype=export_dtype)
    dummy_eps = torch.full((dummy_n,), 0.02, dtype=export_dtype)

    if cfg.features.invariant_set == "pope5":
        example_inputs: tuple[torch.Tensor, ...] = (dummy_grad_u, dummy_k, dummy_eps)
    else:
        dummy_gp = torch.randn((dummy_n, 3), dtype=export_dtype)
        dummy_gk = torch.randn((dummy_n, 3), dtype=export_dtype)
        dummy_u_mean = torch.randn((dummy_n, 3), dtype=export_dtype)
        example_inputs = (dummy_grad_u, dummy_k, dummy_eps, dummy_gp, dummy_gk, dummy_u_mean)

    traced = torch.jit.trace(wrapper, example_inputs)
    ts_path = out_dir / "tbnn_openfoam.pt"
    traced.save(str(ts_path))

    # Export portable JSON contract (ABI v1.1) for Rust (cfd-kernels-rs) / OpenFOAM C++ engines
    min_lv = float(getattr(model, "min_log_var", -13.0))
    max_lv = float(getattr(model, "max_log_var", 0.0))
    if hasattr(model, "members") and len(model.members) > 0:
        min_lv = float(getattr(model.members[0], "min_log_var", min_lv))
        max_lv = float(getattr(model.members[0], "max_log_var", max_lv))

    sanitized_feature_stats = dict(feature_stats)
    sanitized_feature_stats["std"] = [float(v) for v in wrapper.inv_std.detach().cpu().tolist()]

    json_payload: dict[str, Any] = {
        "schema_version": "1.1",
        "model_name": cfg.model.name,
        "invariant_set": cfg.features.invariant_set,
        "n_invariants": cfg.model.n_invariants,
        "n_basis": cfg.model.n_basis,
        "scaling": cfg.features.scaling,
        "invariant_norm": cfg.features.invariant_norm,
        "max_norm": cfg.features.max_norm,
        "standardize": cfg.features.standardize,
        "expect_openfoam_grad": expect_openfoam_grad,
        "c_mu": cfg.model.c_mu,
        "min_log_var": min_lv,
        "max_log_var": max_lv,
        "feature_stats": sanitized_feature_stats,
        "state_dict": {k_name: v.detach().cpu().tolist() for k_name, v in model.state_dict().items()},
    }
    json_path = out_dir / "tbnn_weights.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    print(f"[export-openfoam] Saved TorchScript model: {ts_path}", flush=True)
    print(f"[export-openfoam] Saved portable JSON ABI: {json_path}", flush=True)
    return ts_path, json_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a TBNN checkpoint to TorchScript (OpenFOAM/LibTorch) and JSON (Rust/C++)."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to TBNN checkpoint (.pt).")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Destination folder (defaults to <run_dir>/export_openfoam).",
    )
    parser.add_argument(
        "--pope-grad-input",
        action="store_true",
        help="Disable automatic OpenFOAM fvc::grad transpose (expect Pope/Ling dU_i/dx_j directly).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    export_tbnn_checkpoint(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        expect_openfoam_grad=not args.pope_grad_input,
    )


if __name__ == "__main__":
    main()
