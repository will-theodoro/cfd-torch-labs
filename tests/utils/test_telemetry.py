"""Unit tests for CPU/RAM and CUDA/VRAM hardware telemetry."""

from __future__ import annotations

import json
import tracemalloc
from pathlib import Path

import pytest
import torch

from src.utils.telemetry import HardwareTelemetry, get_process_rss_mb, save_telemetry


def test_hardware_telemetry_cpu_and_json_roundtrip(tmp_path: Path) -> None:
    """Validate CPU timing, tracemalloc peak, RSS reporting, and JSON serialization."""
    was_tracing = tracemalloc.is_tracing()
    with HardwareTelemetry(device="cpu", dtype=torch.float32, label="unit_cpu") as tel:
        # Allocate ~2 MiB transient Python buffer so tracemalloc peak is measurable
        buf = bytearray(2 * 1024 * 1024)
        buf[0] = 1
        tel.record_epoch(1)
        tel.record_epoch(2)
        del buf

    # Context manager must restore tracemalloc state cleanly
    assert tracemalloc.is_tracing() == was_tracing

    rep = tel.report
    assert rep["label"] == "unit_cpu"
    assert rep["device"] == "cpu"
    assert rep["dtype"] == "float32"
    assert rep["wall_time_s"] >= 0.0
    assert rep["epochs_recorded"] == 2
    assert rep["ms_per_epoch"] is not None and rep["ms_per_epoch"] >= 0.0
    assert rep["peak_cpu_alloc_mb"] >= 1.5
    assert rep["peak_vram_mb"] == 0.0
    assert rep["reserved_vram_mb"] == 0.0
    assert rep["cpu_rss_monotonic_growth"] is False

    rss_now = get_process_rss_mb()
    if rss_now is not None:
        assert rss_now > 0.0
        assert rep["cpu_rss_start_mb"] is not None
        assert rep["cpu_rss_end_mb"] is not None
        assert rep["cpu_rss_delta_mb"] is not None

    summary = tel.format_summary()
    assert "[Hardware Telemetry:unit_cpu]" in summary
    assert "CPU alloc_peak=" in summary

    out_path = save_telemetry(tmp_path / "nested" / "hardware_telemetry.json", rep)
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["label"] == "unit_cpu"
    assert loaded["peak_cpu_alloc_mb"] == rep["peak_cpu_alloc_mb"]
    assert len(loaded["epoch_samples"]) == 2


def test_hardware_telemetry_monotonic_rss_leak_indicator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Detect synthetic monotonic RSS growth while staying silent on flat/noisy RSS."""
    from src.utils import telemetry as telemetry_mod

    # 1. Monotonic +2.0 MiB/epoch leak across 5 epochs -> flagged
    rss_values = iter([100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 110.0])
    monkeypatch.setattr(telemetry_mod, "get_process_rss_mb", lambda: next(rss_values))
    with HardwareTelemetry(
        device="cpu",
        label="leak_sim",
        monotonic_min_epochs=4,
        monotonic_slope_threshold_mb=0.5,
    ) as tel_leak:
        for ep in range(1, 6):
            tel_leak.record_epoch(ep)

    assert tel_leak.report["cpu_rss_monotonic_growth"] is True
    assert tel_leak.report["rss_slope_mb_per_epoch"] == pytest.approx(2.0, abs=1e-4)

    # 2. Stable oscillating RSS -> NOT flagged
    stable_values = iter([100.0, 100.5, 100.2, 100.4, 100.1, 100.3, 100.2])
    monkeypatch.setattr(telemetry_mod, "get_process_rss_mb", lambda: next(stable_values))
    with HardwareTelemetry(
        device="cpu",
        label="stable_sim",
        monotonic_min_epochs=4,
        monotonic_slope_threshold_mb=0.5,
    ) as tel_ok:
        for ep in range(1, 6):
            tel_ok.record_epoch(ep)

    assert tel_ok.report["cpu_rss_monotonic_growth"] is False
    assert abs(float(tel_ok.report["rss_slope_mb_per_epoch"])) < 0.2


def test_hardware_telemetry_nested_and_exception_safe() -> None:
    """Nested sessions preserve outer tracemalloc and exceptions still clean up."""
    with HardwareTelemetry(device="cpu", label="outer") as outer:
        with HardwareTelemetry(device="cpu", label="inner") as inner:
            _ = bytearray(512 * 1024)
        assert tracemalloc.is_tracing()
        assert inner.report["wall_time_s"] >= 0.0
    assert outer.report["wall_time_s"] >= 0.0

    with (
        pytest.raises(RuntimeError, match="boom"),
        HardwareTelemetry(device="cpu", label="failing") as tel_err,
    ):
        raise RuntimeError("boom")
    assert tel_err.is_active is False
    assert "wall_time_s" in tel_err.report


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for VRAM telemetry")
def test_hardware_telemetry_cuda_vram() -> None:
    """Validate CUDA peak_vram_mb, reserved_vram_mb, and GPU metadata reporting."""
    dev = torch.device("cuda")
    torch.cuda.empty_cache()

    with HardwareTelemetry(device=dev, dtype=torch.float32, label="unit_cuda") as tel:
        # Allocate 16 MiB tensor on CUDA (4,194,304 float32 elements)
        tensor = torch.ones((4 * 1024 * 1024,), device=dev, dtype=torch.float32)
        tel.record_epoch(1, sync_cuda=True)
        del tensor

    rep = tel.report
    assert rep["device"] == "cuda"
    assert rep["gpu_name"] is not None and len(rep["gpu_name"]) > 0
    assert rep["cuda_version"] is not None
    assert rep["peak_vram_mb"] >= 15.0
    assert rep["reserved_vram_mb"] >= rep["peak_vram_mb"]
    assert "CUDA VRAM peak=" in tel.format_summary()
