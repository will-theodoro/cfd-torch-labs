"""Verification tests for generational configs layout and multi-generation benchmark suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.pipelines.benchmark_suite import (
    load_suite_config,
    run_benchmark_suite,
    validate_seed_statistical_power,
)
from src.pipelines.pinn_config import load_config
from src.pipelines.tbnn_config import load_tbnn_config


def test_all_committed_configs_parse_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    pinn_configs = sorted((repo_root / "configs" / "pinn").glob("*.yaml"))
    assert len(pinn_configs) >= 3
    for path in pinn_configs:
        cfg = load_config(path)
        assert cfg.physics.reynolds > 0

    tbnn_configs = sorted(
        p
        for p in (repo_root / "configs" / "turbulence").rglob("*.yaml")
        if "suites" not in p.parts
    )
    assert len(tbnn_configs) >= 6
    for path in tbnn_configs:
        cfg = load_tbnn_config(path)
        assert cfg.model.name

    suite_configs = sorted((repo_root / "configs" / "turbulence" / "suites").glob("*.yaml"))
    assert len(suite_configs) >= 2
    for path in suite_configs:
        suite = load_suite_config(path)
        assert len(suite.entries) >= 2
        for entry in suite.entries:
            assert (repo_root / entry.config).is_file()


def test_benchmark_suite_runs_end_to_end_and_writes_provenance(tmp_path: Path) -> None:
    cfg_gen1 = tmp_path / "gen1.yaml"
    cfg_gen2 = tmp_path / "gen2.yaml"
    base_ds = {
        "source": "synthetic_duct",
        "train_reynolds": [1800.0, 2400.0],
        "val_reynolds": [2200.0],
        "test_reynolds": [2000.0],
        "synthetic_grid_size": 12,
    }
    cfg_gen1.write_text(
        yaml.safe_dump(
            {
                "experiment_name": "suite_smoke_gen1",
                "seed": 7,
                "dataset": base_ds,
                "features": {"scaling": "ling2016", "invariant_set": "pope5"},
                "model": {"name": "ling_tbnn", "hidden_dim": 8, "num_layers": 2},
                "training": {"epochs": 1, "batch_size": 32, "run_aposteriori_solver": False},
            }
        ),
        encoding="utf-8",
    )
    cfg_gen2.write_text(
        yaml.safe_dump(
            {
                "experiment_name": "suite_smoke_gen2",
                "seed": 7,
                "dataset": base_ds,
                "features": {
                    "scaling": "wu2018",
                    "invariant_set": "wu47",
                    "invariant_norm": "signed_log",
                    "max_norm": None,
                },
                "model": {
                    "name": "ensemble_tbnn",
                    "hidden_dim": 8,
                    "num_blocks": 1,
                    "ensemble_size": 2,
                },
                "training": {"epochs": 1, "batch_size": 32, "run_aposteriori_solver": False},
            }
        ),
        encoding="utf-8",
    )
    suite_yaml = tmp_path / "smoke_suite.yaml"
    suite_yaml.write_text(
        yaml.safe_dump(
            {
                "suite_name": "smoke_gen1_vs_gen2",
                "description": "Fast smoke suite across Gen 1 and Gen 2.",
                "seed_override": 11,
                "entries": [
                    {"label": "Gen 1 Ling", "generation": "gen1_ling2016", "config": str(cfg_gen1)},
                    {
                        "label": "Gen 2 Wu UQ",
                        "generation": "gen2_wu2018_2019_uq",
                        "config": str(cfg_gen2),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "suite_out"
    summary = run_benchmark_suite(
        suite_path=suite_yaml,
        device_str="cpu",
        output_dir=out_dir,
        epochs_override=1,
        disable_aposteriori=True,
    )

    assert len(summary["results"]) == 2
    assert summary["suite_config_sha256"]
    assert (out_dir / "suite_summary.json").is_file()
    assert (out_dir / "suite_summary.csv").is_file()
    assert (out_dir / "suite_summary.md").is_file()

    saved = json.loads((out_dir / "suite_summary.json").read_text(encoding="utf-8"))
    assert saved["results"][0]["generation"] == "gen1_ling2016"
    assert saved["results"][0]["uq_coverage_95"] is None
    assert saved["results"][1]["generation"] == "gen2_wu2018_2019_uq"
    assert saved["results"][1]["uq_coverage_95"] is not None
    md_text = (out_dir / "suite_summary.md").read_text(encoding="utf-8")
    assert "Gen 1 Ling" in md_text and "Gen 2 Wu UQ" in md_text


def test_benchmark_suite_paired_stats_and_ci95() -> None:
    """Multi-seed aggregation computes exact 95% Student-t CI and paired permutation p-value."""
    from src.pipelines.benchmark_suite import _aggregate_multiseed_rows

    seeds = [42, 123, 7, 2024, 99]
    base_rmse = [0.230, 0.226, 0.228, 0.229, 0.225]
    impr_rmse = [0.200, 0.198, 0.201, 0.199, 0.197]
    rows = []
    for label, vals in (("Gen 1a", base_rmse), ("Gen 2c", impr_rmse)):
        for s, v in zip(seeds, vals, strict=True):
            rows.append(
                {
                    "label": label,
                    "generation": "gen",
                    "model": "m",
                    "invariant_set": "wu47",
                    "seed": s,
                    "rmse_frobenius": v,
                    "rmse_reduction_vs_boussinesq_pct": (1.0 - v / 0.277) * 100.0,
                    "rmse_reduction_vs_sst_pct": None,
                    "r2_b22_minus_b33": 0.5,
                    "b_opt_lin_rmse": None,
                    "b_perp_rmse": None,
                    "pred_explicit_anisotropy_ratio": None,
                    "uq_coverage_68": None,
                    "uq_coverage_95": None,
                    "uq_calibration_ece": None,
                    "uq_conformal_coverage_95": None,
                    "uq_conformal_ece": None,
                    "uq_error_corr": None,
                }
            )
    agg = _aggregate_multiseed_rows(rows)
    assert len(agg) == 2
    assert agg[0]["rmse_frobenius_ci95"] > 0.0
    # 5 paired seeds all strictly negative -> exact 2-sided sign-flip p = 2 / 2^5 = 0.0625
    assert abs(agg[1]["paired_perm_p_vs_first"] - 0.0625) < 1e-12
    assert agg[1]["paired_t_stat_vs_first"] < -10.0


def test_seed_statistical_power_warning_and_10seed_lgo_suite() -> None:
    """Warn explicitly when len(seeds) < 6 (p_min = 2 / 2^N > 0.05) and enforce 10-seed LGO default."""
    with pytest.warns(UserWarning, match=r"p_min = 2 / 2\^5 = 0\.0625"):
        info5 = validate_seed_statistical_power([42, 123, 7, 2024, 99])
    assert info5["n_seeds"] == 5
    assert abs(info5["min_two_sided_permutation_p"] - 0.0625) < 1e-12
    assert info5["can_reach_alpha_005"] is False
    assert info5["publication_ready"] is False
    assert info5["regime"] == "underpowered"

    with pytest.warns(UserWarning, match=r"QUICK SMOKE-TEST"):
        info_quick = validate_seed_statistical_power([42, 123], quick_mode=True)
    assert info_quick["regime"] == "quick_smoke_test"
    assert info_quick["publication_ready"] is False

    # 10 seeds: publication-grade (p_min = 2 / 1024 = 0.001953125), zero warning
    info10 = validate_seed_statistical_power(list(range(10)))
    assert info10["can_reach_alpha_005"] is True
    assert info10["publication_ready"] is True
    assert info10["regime"] == "publication"
    assert info10["warning"] is None
    assert abs(info10["min_two_sided_permutation_p"] - (2.0 / 1024.0)) < 1e-12

    # LGO publication suite defaults to 10 seeds with explicit quick smoke-test subset
    repo_root = Path(__file__).resolve().parents[2]
    lgo_suite = load_suite_config(
        repo_root / "configs" / "turbulence" / "suites" / "leave_geometry_out_mcconkey_hills.yaml"
    )
    assert len(lgo_suite.seeds) == 10
    assert len(lgo_suite.quick_seeds) >= 1
    assert lgo_suite.quick_epochs is not None and lgo_suite.quick_epochs > 0
