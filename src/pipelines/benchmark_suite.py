"""Reproducible multi-generation TBNN benchmark suite runner.

Executes a YAML manifest of turbulence closure generations (Gen 0 -> Gen 5) on
identical physical splits and emits a unified provenance-tracked comparison bundle:
  - ``suite_summary.json`` (full git/hardware provenance + per-generation metrics)
  - ``suite_summary.csv``  (machine-readable tabular summary)
  - ``suite_summary.md``   (Markdown comparison table ready for papers/READMEs)
"""

from __future__ import annotations

import csv
import gc
import hashlib
import itertools
import json
import math
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.pipelines.tbnn_config import load_tbnn_config, tbnn_config_to_dict
from src.pipelines.tbnn_runner import train_tbnn
from src.utils.reproducibility import collect_environment_metadata, resolve_device

MIN_SEEDS_ALPHA_005: int = 6
PUBLICATION_RECOMMENDED_SEEDS: int = 10


def validate_seed_statistical_power(
    seeds: Sequence[int | None],
    *,
    quick_mode: bool = False,
    emit_warning: bool = True,
) -> dict[str, Any]:
    """Check paired permutation statistical power for a benchmark seed schedule.

    For a two-sided exact paired sign-flip permutation test over ``N`` seeds, the minimum
    attainable p-value is ``p_min = 2 / 2^N``. Consequently, ``N < 6`` yields
    ``p_min >= 2 / 32 = 0.0625 > 0.05`` and cannot reach ``alpha = 0.05`` significance even
    when all ``N/N`` seeds improve monotonically.
    """
    n_seeds = len(seeds)
    p_min: float | None = float(2.0 / (2**n_seeds)) if n_seeds >= 1 else None
    can_reach_005 = n_seeds >= MIN_SEEDS_ALPHA_005
    publication_ready = (n_seeds >= PUBLICATION_RECOMMENDED_SEEDS) and (not quick_mode)

    warning_msg: str | None = None
    if quick_mode:
        regime = "quick_smoke_test"
        p_desc = f"p_min = 2 / 2^{n_seeds} = {p_min:.4f}" if p_min is not None else "n=0"
        warning_msg = (
            f"Benchmark suite running in QUICK SMOKE-TEST mode (N={n_seeds} seeds, {p_desc}). "
            "Per PHYSICS_RULES.md §9, quick-mode results are strictly smoke tests and must "
            "not be used for scientific or publication claims."
        )
    elif not can_reach_005:
        regime = "underpowered"
        p_desc = f"{p_min:.4f}" if p_min is not None else "n/a"
        warning_msg = (
            f"Statistical power warning: len(seeds)={n_seeds} < {MIN_SEEDS_ALPHA_005}. "
            f"The two-sided paired sign-flip permutation test has a mathematical floor of "
            f"p_min = 2 / 2^{n_seeds} = {p_desc} (> 0.05), so alpha=0.05 significance is "
            f"unattainable even with {n_seeds}/{n_seeds} monotonic wins. Use at least "
            f"{MIN_SEEDS_ALPHA_005} seeds (or {PUBLICATION_RECOMMENDED_SEEDS} seeds for "
            f"publication-grade LGO benchmarks)."
        )
    elif n_seeds < PUBLICATION_RECOMMENDED_SEEDS:
        regime = "exploratory"
    else:
        regime = "publication"

    if emit_warning and warning_msg is not None:
        warnings.warn(warning_msg, UserWarning, stacklevel=2)
        print(f"[cfd-torch-labs:suite WARNING] {warning_msg}", flush=True)

    return {
        "n_seeds": n_seeds,
        "min_two_sided_permutation_p": p_min,
        "can_reach_alpha_005": can_reach_005,
        "publication_ready": publication_ready,
        "regime": regime,
        "warning": warning_msg,
    }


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
    seeds: tuple[int, ...] = ()
    quick_seeds: tuple[int, ...] = ()
    quick_epochs: int | None = None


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
    seeds_raw = raw.get("seeds")
    seeds = tuple(int(s) for s in seeds_raw) if seeds_raw else ()
    quick_seeds_raw = raw.get("quick_seeds")
    quick_seeds = tuple(int(s) for s in quick_seeds_raw) if quick_seeds_raw else ()
    quick_epochs = int(raw["quick_epochs"]) if raw.get("quick_epochs") is not None else None
    return BenchmarkSuiteConfig(
        suite_name=str(raw.get("suite_name", suite_path.stem)),
        description=str(raw.get("description", "")),
        output_root=str(raw.get("output_root", "outputs/runs")),
        entries=entries,
        seed_override=int(raw["seed_override"]) if raw.get("seed_override") is not None else None,
        seeds=seeds,
        quick_seeds=quick_seeds,
        quick_epochs=quick_epochs,
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_resolved_dict(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _format_markdown_table(rows: list[dict[str, Any]]) -> str:
    has_sst = any(r.get("rans_sst_rmse_frobenius") is not None for r in rows)
    sst_hdr = " vs SST nut |" if has_sst else ""
    sst_sep = " :---: |" if has_sst else ""
    header = (
        f"| Label | Generation | Model | Invariants | Frob RMSE | vs Boussinesq |{sst_hdr} "
        "$R^2(b_{22}-b_{33})$ | $b^{\\text{opt}}$ RMSE | $b^{\\perp}$ RMSE | "
        "Explicit Ratio | Unrealizable | UQ 68/95% (ECE) | Elapsed (s) |\n"
        f"| :--- | :--- | :--- | :--- | :---: | :---: |{sst_sep} :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    lines = [header]
    for r in rows:
        if r.get("uq_coverage_95") is not None:
            c68 = r.get("uq_coverage_68")
            ece = r.get("uq_calibration_ece")
            uq_str = (
                f"{c68:.1%}/{r['uq_coverage_95']:.1%} ({ece:.3f})"
                if (c68 is not None and ece is not None)
                else f"{r['uq_coverage_95']:.1%}"
            )
        else:
            uq_str = "—"
        b_opt_s = f"{r['b_opt_lin_rmse']:.4f}" if r.get("b_opt_lin_rmse") is not None else "—"
        b_perp_s = f"{r['b_perp_rmse']:.4f}" if r.get("b_perp_rmse") is not None else "—"
        exp_r = (
            f"{r['pred_explicit_anisotropy_ratio']:.2f}"
            if r.get("pred_explicit_anisotropy_ratio") is not None
            else "—"
        )
        sst_cell = (
            f" {r['rmse_reduction_vs_sst_pct']:+.1f}% |"
            if (has_sst and r.get("rmse_reduction_vs_sst_pct") is not None)
            else (" — |" if has_sst else "")
        )
        lines.append(
            f"| {r['label']} | `{r['generation']}` | `{r['model']}` | `{r['invariant_set']}` "
            f"| {r['rmse_frobenius']:.4f} | {r['rmse_reduction_vs_boussinesq_pct']:+.1f}% |{sst_cell} "
            f"{r['r2_b22_minus_b33']:.4f} | {b_opt_s} | {b_perp_s} | {exp_r} "
            f"| {r['final_unrealizable_rate']:.2%} | {uq_str} | {r['elapsed_seconds']:.1f} |"
        )
    return "\n".join(lines) + "\n"


# Exact two-sided 95% Student-t critical values t_{0.975, df} for df = 1..15 (else 1.96)
_T_CRIT_95: dict[int, float] = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
    11: 2.2010,
    12: 2.1788,
    13: 2.1604,
    14: 2.1448,
    15: 2.1314,
}


def _paired_permutation_p_value(diffs: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value (distribution-free, zero deps)."""
    n = int(diffs.shape[0])
    if n < 2:
        return float("nan")
    obs = abs(float(np.mean(diffs)))
    if obs < 1e-15:
        return 1.0
    if n <= 12:
        exceed = 0
        total = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            val = abs(float(np.mean(diffs * np.asarray(signs))))
            if val >= obs - 1e-15:
                exceed += 1
        return float(exceed / total)
    rng = np.random.default_rng(0)
    signs = rng.choice((-1.0, 1.0), size=(4096, n))
    vals = np.abs(np.mean(signs * diffs[None, :], axis=1))
    return float((np.sum(vals >= obs - 1e-15) + 1) / (vals.shape[0] + 1))


def _aggregate_multiseed_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-entry metrics across multiple seeds into mean, std, 95% CI & paired stats."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(r["label"], []).append(r)

    agg: list[dict[str, Any]] = []
    metric_keys = (
        "rmse_frobenius",
        "rmse_reduction_vs_boussinesq_pct",
        "rmse_reduction_vs_sst_pct",
        "r2_b22_minus_b33",
        "b_opt_lin_rmse",
        "b_perp_rmse",
        "pred_explicit_anisotropy_ratio",
        "uq_coverage_68",
        "uq_coverage_95",
        "uq_calibration_ece",
        "uq_conformal_coverage_95",
        "uq_conformal_coverage_unweighted",
        "uq_conformal_coverage_weighted",
        "uq_conformal_mpiw",
        "uq_conformal_ece",
        "uq_error_corr",
    )
    baseline_by_seed: dict[int, float] | None = None
    for idx, (label, group) in enumerate(grouped.items()):
        first = group[0]
        by_seed = {int(g["seed"]): float(g["rmse_frobenius"]) for g in group}
        if idx == 0:
            baseline_by_seed = by_seed
        item: dict[str, Any] = {
            "label": label,
            "generation": first["generation"],
            "model": first["model"],
            "invariant_set": first["invariant_set"],
            "n_seeds": len(group),
            "seeds": [int(g["seed"]) for g in group],
        }
        for mk in metric_keys:
            vals = [float(g[mk]) for g in group if g.get(mk) is not None]
            if vals:
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                t_crit = _T_CRIT_95.get(len(vals) - 1, 1.96) if len(vals) > 1 else 0.0
                ci95 = float(t_crit * std_v / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
                item[f"{mk}_mean"] = mean_v
                item[f"{mk}_std"] = std_v
                item[f"{mk}_ci95"] = ci95
            else:
                item[f"{mk}_mean"] = None
                item[f"{mk}_std"] = None
                item[f"{mk}_ci95"] = None

        # Paired statistical comparison vs first suite entry on identical seeds
        if idx > 0 and baseline_by_seed is not None:
            common_seeds = sorted(set(by_seed).intersection(baseline_by_seed))
            if len(common_seeds) >= 2:
                diffs = np.asarray(
                    [by_seed[s] - baseline_by_seed[s] for s in common_seeds], dtype=np.float64
                )
                d_mean = float(np.mean(diffs))
                d_std = float(np.std(diffs, ddof=1))
                t_stat = d_mean / max(d_std / math.sqrt(len(diffs)), 1e-12)
                p_perm = _paired_permutation_p_value(diffs)
                item["paired_delta_vs_first_mean"] = d_mean
                item["paired_t_stat_vs_first"] = float(t_stat)
                item["paired_perm_p_vs_first"] = float(p_perm)
        agg.append(item)
    return agg


def _format_aggregated_markdown_table(agg_rows: list[dict[str, Any]]) -> str:
    has_sst = any(r.get("rmse_reduction_vs_sst_pct_mean") is not None for r in agg_rows)
    sst_hdr = " vs SST nut |" if has_sst else ""
    sst_sep = " :---: |" if has_sst else ""
    header = (
        f"| Label | Model | Invariants | Seeds | Frob RMSE (mean ± std [95% CI]) | Paired p vs Gen 1a | vs Boussinesq |{sst_hdr} "
        "$b^{\\text{opt}}$ RMSE | $b^{\\perp}$ RMSE | UQ 68/95% (ECE) |\n"
        f"| :--- | :--- | :--- | :---: | :---: | :---: | :---: |{sst_sep} :---: | :---: | :---: |"
    )
    lines = [header]
    for r in agg_rows:
        frob = (
            f"{r['rmse_frobenius_mean']:.4f} ± {r['rmse_frobenius_std']:.4f} "
            f"[±{r['rmse_frobenius_ci95']:.4f}]"
        )
        p_str = (
            f"`p={r['paired_perm_p_vs_first']:.4f}`"
            if r.get("paired_perm_p_vs_first") is not None
            else "ref"
        )
        bous = (
            f"{r['rmse_reduction_vs_boussinesq_pct_mean']:+.1f}% ± "
            f"{r['rmse_reduction_vs_boussinesq_pct_std']:.1f}%"
        )
        sst_cell = (
            f" {r['rmse_reduction_vs_sst_pct_mean']:+.1f}% ± {r['rmse_reduction_vs_sst_pct_std']:.1f}% |"
            if (has_sst and r.get("rmse_reduction_vs_sst_pct_mean") is not None)
            else (" — |" if has_sst else "")
        )
        b_opt = (
            f"{r['b_opt_lin_rmse_mean']:.4f} ± {r['b_opt_lin_rmse_std']:.4f}"
            if r.get("b_opt_lin_rmse_mean") is not None
            else "—"
        )
        b_perp = (
            f"{r['b_perp_rmse_mean']:.4f} ± {r['b_perp_rmse_std']:.4f}"
            if r.get("b_perp_rmse_mean") is not None
            else "—"
        )
        if r.get("uq_coverage_95_mean") is not None:
            uq_str = (
                f"{r['uq_coverage_68_mean']:.1%}/{r['uq_coverage_95_mean']:.1%} "
                f"({r['uq_calibration_ece_mean']:.3f})"
            )
            if r.get("uq_conformal_coverage_weighted_mean") is not None:
                uq_str += f" [w-conf95: {r['uq_conformal_coverage_weighted_mean']:.1%}]"
            elif r.get("uq_conformal_coverage_95_mean") is not None:
                uq_str += f" [conf95: {r['uq_conformal_coverage_95_mean']:.1%}]"
        else:
            uq_str = "—"
        lines.append(
            f"| {r['label']} | `{r['model']}` | `{r['invariant_set']}` | {r['n_seeds']} "
            f"| {frob} | {p_str} | {bous} |{sst_cell} {b_opt} | {b_perp} | {uq_str} |"
        )
    return "\n".join(lines) + "\n"


def run_benchmark_suite(
    suite_path: str | Path,
    device_str: str = "auto",
    output_dir: str | Path | None = None,
    seed_override: int | None = None,
    epochs_override: int | None = None,
    disable_aposteriori: bool = False,
    quick: bool = False,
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

    effective_epochs = epochs_override
    if seed_override is not None:
        seed_schedule: list[int | None] = [int(seed_override)]
    elif quick:
        if suite.quick_seeds:
            seed_schedule = [int(s) for s in suite.quick_seeds]
        elif suite.seeds:
            seed_schedule = [int(s) for s in suite.seeds[:2]]
        elif suite.seed_override is not None:
            seed_schedule = [int(suite.seed_override)]
        else:
            seed_schedule = [42]
        if effective_epochs is None and suite.quick_epochs is not None:
            effective_epochs = int(suite.quick_epochs)
    elif suite.seeds:
        seed_schedule = [int(s) for s in suite.seeds]
    elif suite.seed_override is not None:
        seed_schedule = [int(suite.seed_override)]
    else:
        seed_schedule = [None]

    stat_power = validate_seed_statistical_power(
        seed_schedule,
        quick_mode=quick,
        emit_warning=True,
    )
    multi_seed = len(seed_schedule) > 1
    rows: list[dict[str, Any]] = []
    # Reuse loaded .npz splits & prepared Pope/Wu feature tensors across seeds and arms
    # (prevents redundant CPU feature extraction and ~800 MiB RAM churn per seed)
    split_cache: dict[str, Any] = {}

    try:
        for idx, entry in enumerate(suite.entries, start=1):
            cfg_path = Path(entry.config)
            for run_seed in seed_schedule:
                cfg = load_tbnn_config(cfg_path, overrides=list(entry.overrides) or None)
                if run_seed is not None:
                    cfg.seed = run_seed
                if effective_epochs is not None:
                    cfg.training.epochs = int(effective_epochs)
                    cfg.training.log_every = min(
                        cfg.training.log_every, max(cfg.training.epochs, 1)
                    )
                if disable_aposteriori:
                    cfg.training.run_aposteriori_solver = False
                resolved_sha = _sha256_resolved_dict(tbnn_config_to_dict(cfg))

                suffix = f"_seed{cfg.seed}" if multi_seed else ""
                entry_dir = suite_dir / f"{idx:02d}_{entry.generation}_{cfg.model.name}{suffix}"
                t0 = time.perf_counter()
                train_tbnn(
                    cfg,
                    device_str=device_str,
                    run_dir=entry_dir,
                    skip_eval=False,
                    split_cache=split_cache,
                )
                elapsed = time.perf_counter() - t0

                metrics = json.loads((entry_dir / "metrics.json").read_text(encoding="utf-8"))
                overall = metrics["overall_test"]
                bous = overall.get("boussinesq_baseline", {})
                sst = overall.get("rans_sst_baseline")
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
                        "boussinesq_rmse_frobenius": float(
                            bous.get("rmse_frobenius", float("nan"))
                        ),
                        "rmse_reduction_vs_boussinesq_pct": float(
                            bous.get("tbnn_frob_rmse_reduction_pct", 0.0)
                        ),
                        "rans_sst_rmse_frobenius": (
                            float(sst["rmse_frobenius"]) if sst is not None else None
                        ),
                        "rmse_reduction_vs_sst_pct": (
                            float(sst["tbnn_frob_rmse_reduction_pct"]) if sst is not None else None
                        ),
                        "r2_b22_minus_b33": float(overall["normal_diff_b22_minus_b33"]["r2"]),
                        "b_opt_lin_rmse": (
                            float(cond["b_opt_lin_rmse"]) if "b_opt_lin_rmse" in cond else None
                        ),
                        "b_perp_rmse": (
                            float(cond["b_perp_rmse"]) if "b_perp_rmse" in cond else None
                        ),
                        "pred_explicit_anisotropy_ratio": (
                            float(cond["pred_explicit_anisotropy_ratio"])
                            if "pred_explicit_anisotropy_ratio" in cond
                            else None
                        ),
                        "final_unrealizable_rate": float(overall["realizability_violation_rate"]),
                        "raw_unrealizable_rate": float(
                            overall.get("raw_realizability_violation_rate", 0.0)
                        ),
                        "uq_coverage_68": float(uq["coverage_68pct"]) if uq is not None else None,
                        "uq_coverage_95": float(uq["coverage_95pct"]) if uq is not None else None,
                        "uq_calibration_ece": (
                            float(uq["calibration_ece"]) if uq is not None else None
                        ),
                        "uq_conformal_coverage_95": (
                            float(uq["conformal_uq"]["coverage_95pct"])
                            if (uq is not None and "conformal_uq" in uq)
                            else None
                        ),
                        "uq_conformal_coverage_unweighted": (
                            float(uq["conformal_uq"]["conformal_coverage_unweighted"])
                            if (
                                uq is not None
                                and "conformal_uq" in uq
                                and "conformal_coverage_unweighted" in uq["conformal_uq"]
                            )
                            else None
                        ),
                        "uq_conformal_coverage_weighted": (
                            float(uq["conformal_uq"]["conformal_coverage_weighted"])
                            if (
                                uq is not None
                                and "conformal_uq" in uq
                                and "conformal_coverage_weighted" in uq["conformal_uq"]
                            )
                            else None
                        ),
                        "uq_conformal_mpiw": (
                            float(uq["conformal_uq"]["conformal_mpiw"])
                            if (
                                uq is not None
                                and "conformal_uq" in uq
                                and "conformal_mpiw" in uq["conformal_uq"]
                            )
                            else None
                        ),
                        "uq_conformal_ece": (
                            float(uq["conformal_uq"]["calibration_ece"])
                            if (uq is not None and "conformal_uq" in uq)
                            else None
                        ),
                        "uq_error_corr": (
                            float(uq["error_uncertainty_corr"]) if uq is not None else None
                        ),
                        "elapsed_seconds": float(elapsed),
                        "run_dir": str(entry_dir),
                    }
                )
    finally:
        split_cache.clear()
        gc.collect()

    aggregated = _aggregate_multiseed_rows(rows) if multi_seed else None
    provenance = collect_environment_metadata(seed=seed_schedule[0] or 0, device=device)
    summary: dict[str, Any] = {
        "suite_name": suite.suite_name,
        "description": suite.description,
        "suite_config_path": str(Path(suite_path)),
        "suite_config_sha256": _sha256_file(Path(suite_path)),
        "regime": stat_power["regime"],
        "quick_mode": bool(quick),
        "statistical_power": stat_power,
        "seeds": [s for s in seed_schedule if s is not None],
        "provenance": provenance,
        "results": rows,
    }
    if aggregated is not None:
        summary["aggregated"] = aggregated

    (suite_dir / "suite_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if rows:
        with (suite_dir / "suite_summary.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    md_parts = [
        f"# Benchmark Suite: `{suite.suite_name}`\n\n",
        f"{suite.description}\n\n",
        f"- **Device:** `{provenance.get('device')}` | **Git Commit:** `{provenance.get('git_commit')}` "
        f"| **Regime:** `{stat_power['regime']}` | **Seeds:** `{stat_power['n_seeds']}` "
        f"(`p_min = {stat_power['min_two_sided_permutation_p']:.5f}`)\n\n",
    ]
    if stat_power["warning"]:
        md_parts.append(f"> **WARNING:** {stat_power['warning']}\n\n")
    if aggregated is not None:
        md_parts.append("## Multi-Seed Summary (mean ± std)\n\n")
        md_parts.append(_format_aggregated_markdown_table(aggregated))
        md_parts.append("\n## Individual Seed Runs\n\n")
    md_parts.append(_format_markdown_table(rows))
    (suite_dir / "suite_summary.md").write_text("".join(md_parts), encoding="utf-8")
    return summary
