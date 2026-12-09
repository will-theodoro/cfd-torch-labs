"""Reproducible multi-generation TBNN benchmark suite runner.

Executes a YAML manifest of turbulence closure generations (Gen 0 -> Gen 5) on
identical physical splits and emits a unified provenance-tracked comparison bundle:
  - ``suite_summary.json`` (full git/hardware provenance + per-generation metrics)
  - ``suite_summary.csv``  (machine-readable tabular summary)
  - ``suite_summary.md``   (Markdown comparison table ready for papers/READMEs)
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.pipelines.tbnn_config import load_tbnn_config, tbnn_config_to_dict
from src.pipelines.tbnn_runner import train_tbnn
from src.utils.reproducibility import collect_environment_metadata, resolve_device


@dataclass(frozen=True)
class SuiteEntry:
    """One closure generation entry inside a benchmark suite manifest."""

    label: str
    generation: str
    config: str
    overrides: tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchmarkSuiteConfig:
    """Validated multi-generation benchmark suite manifest."""

    suite_name: str
    description: str
    output_root: str
    entries: tuple[SuiteEntry, ...]
    seed_override: int | None = None


def load_suite_config(path: str | Path) -> BenchmarkSuiteConfig:
    """Parse and validate a benchmark suite YAML file."""
    suite_path = Path(path)
    raw = yaml.safe_load(suite_path.read_text(encoding="utf-8")) or {}
    entries_raw = raw.get("entries") or []
    if not entries_raw:
        raise ValueError(f"Benchmark suite {suite_path} must define at least one entry.")
    entries = tuple(
        SuiteEntry(
            label=str(item["label"]),
            generation=str(item["generation"]),
            config=str(item["config"]),
            overrides=tuple(str(ov) for ov in (item.get("overrides") or [])),
        )
        for item in entries_raw
    )
    return BenchmarkSuiteConfig(
        suite_name=str(raw.get("suite_name", suite_path.stem)),
        description=str(raw.get("description", "")),
        output_root=str(raw.get("output_root", "outputs/runs")),
        entries=entries,
        seed_override=int(raw["seed_override"]) if raw.get("seed_override") is not None else None,
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_resolved_dict(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _format_markdown_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Label | Generation | Model | Invariants | Frob RMSE | vs Boussinesq | "
        "$R^2(b_{22}-b_{33})$ | $b^{\\text{opt}}$ RMSE | $b^{\\perp}$ RMSE | "
        "Explicit Ratio | Unrealizable | UQ 95% Cov | Elapsed (s) |\n"
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    lines = [header]
    for r in rows:
        uq_str = f"{r['uq_coverage_95']:.1%}" if r["uq_coverage_95"] is not None else "—"
        b_opt_s = f"{r['b_opt_lin_rmse']:.4f}" if r.get("b_opt_lin_rmse") is not None else "—"
        b_perp_s = f"{r['b_perp_rmse']:.4f}" if r.get("b_perp_rmse") is not None else "—"
        exp_r = (
            f"{r['pred_explicit_anisotropy_ratio']:.2f}"
            if r.get("pred_explicit_anisotropy_ratio") is not None
            else "—"
        )
        lines.append(
            f"| {r['label']} | `{r['generation']}` | `{r['model']}` | `{r['invariant_set']}` "
            f"| {r['rmse_frobenius']:.4f} | {r['rmse_reduction_vs_boussinesq_pct']:+.1f}% "
            f"| {r['r2_b22_minus_b33']:.4f} | {b_opt_s} | {b_perp_s} | {exp_r} "
            f"| {r['final_unrealizable_rate']:.2%} | {uq_str} | {r['elapsed_seconds']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def run_benchmark_suite(
    suite_path: str | Path,
    device_str: str = "auto",
    output_dir: str | Path | None = None,
    seed_override: int | None = None,
    epochs_override: int | None = None,
    disable_aposteriori: bool = False,
) -> dict[str, Any]:
    """Execute all generations in a suite manifest and save unified comparison outputs."""
    suite = load_suite_config(suite_path)
    device = resolve_device(device_str)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suite_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(suite.output_root) / f"suite_{suite.suite_name}_{timestamp}"
    )
    suite_dir.mkdir(parents=True, exist_ok=True)

    effective_seed = seed_override if seed_override is not None else suite.seed_override
    rows: list[dict[str, Any]] = []

    for idx, entry in enumerate(suite.entries, start=1):
        cfg_path = Path(entry.config)
        cfg = load_tbnn_config(cfg_path, overrides=list(entry.overrides) or None)
        if effective_seed is not None:
            cfg.seed = effective_seed
        if epochs_override is not None:
            cfg.training.epochs = int(epochs_override)
            cfg.training.log_every = min(cfg.training.log_every, max(cfg.training.epochs, 1))
        if disable_aposteriori:
            cfg.training.run_aposteriori_solver = False
        resolved_sha = _sha256_resolved_dict(tbnn_config_to_dict(cfg))

        entry_dir = suite_dir / f"{idx:02d}_{entry.generation}_{cfg.model.name}"
        t0 = time.perf_counter()
        train_tbnn(cfg, device_str=device_str, run_dir=entry_dir, skip_eval=False)
        elapsed = time.perf_counter() - t0

        metrics = json.loads((entry_dir / "metrics.json").read_text(encoding="utf-8"))
        overall = metrics["overall_test"]
        bous = overall.get("boussinesq_baseline", {})
        uq = overall.get("uq_calibration")
        cond = overall.get("wu2019_conditioning", {})

        rows.append(
            {
                "label": entry.label,
                "generation": entry.generation,
                "config_path": str(cfg_path),
                "overrides": list(entry.overrides),
                "config_sha256": resolved_sha,
                "model": metrics["model"],
                "invariant_set": metrics["invariant_set"],
                "scaling": metrics["scaling"],
                "seed": cfg.seed,
                "epochs": cfg.training.epochs,
                "rmse_frobenius": float(overall["rmse_frobenius"]),
                "boussinesq_rmse_frobenius": float(bous.get("rmse_frobenius", float("nan"))),
                "rmse_reduction_vs_boussinesq_pct": float(
                    bous.get("tbnn_frob_rmse_reduction_pct", 0.0)
                ),
                "r2_b22_minus_b33": float(overall["normal_diff_b22_minus_b33"]["r2"]),
                "b_opt_lin_rmse": float(cond["b_opt_lin_rmse"]) if "b_opt_lin_rmse" in cond else None,
                "b_perp_rmse": float(cond["b_perp_rmse"]) if "b_perp_rmse" in cond else None,
                "pred_explicit_anisotropy_ratio": (
                    float(cond["pred_explicit_anisotropy_ratio"])
                    if "pred_explicit_anisotropy_ratio" in cond
                    else None
                ),
                "final_unrealizable_rate": float(overall["realizability_violation_rate"]),
                "raw_unrealizable_rate": float(overall.get("raw_realizability_violation_rate", 0.0)),
                "uq_coverage_95": float(uq["coverage_95pct"]) if uq is not None else None,
                "uq_error_corr": float(uq["error_uncertainty_corr"]) if uq is not None else None,
                "elapsed_seconds": float(elapsed),
                "run_dir": str(entry_dir),
            }
        )

    provenance = collect_environment_metadata(seed=effective_seed or 0, device=device)
    summary: dict[str, Any] = {
        "suite_name": suite.suite_name,
        "description": suite.description,
        "suite_config_path": str(Path(suite_path)),
        "suite_config_sha256": _sha256_file(Path(suite_path)),
        "provenance": provenance,
        "results": rows,
    }

    (suite_dir / "suite_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if rows:
        with (suite_dir / "suite_summary.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    md_content = (
        f"# Benchmark Suite: `{suite.suite_name}`\n\n"
        f"{suite.description}\n\n"
        f"- **Device:** `{provenance.get('device')}` | **Git Commit:** `{provenance.get('git_commit')}`\n\n"
        + _format_markdown_table(rows)
    )
    (suite_dir / "suite_summary.md").write_text(md_content, encoding="utf-8")
    return summary
