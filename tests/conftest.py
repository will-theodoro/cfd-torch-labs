"""Shared pytest fixtures, optional --telemetry summary, and CUDA VRAM cleanup guards."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from src.utils.telemetry import HardwareTelemetry

_MIB = 1024.0 * 1024.0


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register optional --telemetry CLI flag for per-test CPU/RAM and CUDA/VRAM reporting."""
    parser.addoption(
        "--telemetry",
        action="store_true",
        default=False,
        help="Record per-test wall time, CPU RSS/alloc, and CUDA VRAM and print a summary table.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Initialize per-session telemetry buffer when --telemetry is active."""
    config._hardware_telemetry_records = []  # type: ignore[attr-defined]


@dataclass(frozen=True)
class CudaVramSnapshot:
    """Point-in-time and peak CUDA memory statistics in MiB."""

    label: str
    allocated_mib: float
    reserved_mib: float
    peak_allocated_mib: float
    peak_reserved_mib: float


class CudaVramGuard:
    """Lightweight CUDA VRAM monitor for integration and GPU regression tests."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device if device is not None else torch.device("cuda")
        self.snapshots: list[CudaVramSnapshot] = []

    def reset_peak(self) -> None:
        """Synchronize and reset peak CUDA memory counters for the next measurement window."""
        if not torch.cuda.is_available():
            return
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

    def snapshot(self, label: str) -> CudaVramSnapshot:
        """Record current and peak allocated/reserved VRAM (in MiB) on ``self.device``."""
        if not torch.cuda.is_available():
            snap = CudaVramSnapshot(
                label=label,
                allocated_mib=0.0,
                reserved_mib=0.0,
                peak_allocated_mib=0.0,
                peak_reserved_mib=0.0,
            )
            self.snapshots.append(snap)
            return snap
        torch.cuda.synchronize(self.device)
        snap = CudaVramSnapshot(
            label=label,
            allocated_mib=torch.cuda.memory_allocated(self.device) / _MIB,
            reserved_mib=torch.cuda.memory_reserved(self.device) / _MIB,
            peak_allocated_mib=torch.cuda.max_memory_allocated(self.device) / _MIB,
            peak_reserved_mib=torch.cuda.max_memory_reserved(self.device) / _MIB,
        )
        self.snapshots.append(snap)
        return snap

    def release_cache(self) -> None:
        """Force garbage collection and return unused PyTorch allocator blocks to CUDA."""
        if not torch.cuda.is_available():
            return
        gc.collect()
        torch.cuda.empty_cache()

    def format_summary(self, header: str = "CUDA VRAM summary") -> str:
        """Format recorded snapshots as a human-readable multi-line report."""
        lines = [f"[{header}]"]
        for s in self.snapshots:
            lines.append(
                f"  - {s.label}: peak_alloc={s.peak_allocated_mib:.2f} MiB | "
                f"peak_reserved={s.peak_reserved_mib:.2f} MiB | "
                f"end_alloc={s.allocated_mib:.2f} MiB | "
                f"end_reserved={s.reserved_mib:.2f} MiB"
            )
        return "\n".join(lines)


@pytest.fixture
def cuda_vram_guard() -> Iterator[CudaVramGuard]:
    """Monitor CUDA VRAM peaks during a test and flush allocator cache on teardown."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")

    guard = CudaVramGuard(torch.device("cuda"))
    guard.release_cache()
    guard.reset_peak()
    try:
        yield guard
    finally:
        guard.release_cache()


@pytest.fixture(autouse=True)
def _cuda_vram_telemetry(request: pytest.FixtureRequest) -> Iterator[None]:
    """Coordinate optional --telemetry profiling with lightweight CUDA VRAM cache hygiene."""
    telemetry_enabled = bool(request.config.getoption("--telemetry", default=False))
    has_cuda = torch.cuda.is_available()

    if telemetry_enabled:
        tel = HardwareTelemetry(
            device=torch.device("cuda" if has_cuda else "cpu"),
            label=request.node.nodeid,
            track_tracemalloc=True,
            reset_cuda_peak=has_cuda,
        )
        tel.start()
        try:
            yield
        finally:
            rep = tel.stop()
            records: list[dict[str, Any]] = getattr(
                request.config, "_hardware_telemetry_records", []
            )
            records.append(
                {
                    "nodeid": request.node.nodeid,
                    "wall_time_s": float(rep["wall_time_s"]),
                    "cpu_rss_delta_mb": rep["cpu_rss_delta_mb"],
                    "peak_cpu_alloc_mb": float(rep["peak_cpu_alloc_mb"]),
                    "peak_vram_mb": float(rep["peak_vram_mb"]),
                    "reserved_vram_mb": float(rep["reserved_vram_mb"]),
                }
            )
            if has_cuda and (rep["peak_vram_mb"] > 0.0 or rep["reserved_vram_mb"] > 0.0):
                gc.collect()
                torch.cuda.empty_cache()
        return

    if not has_cuda:
        yield
        return

    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)
    yield

    peak_alloc = torch.cuda.max_memory_allocated(dev)
    peak_res = torch.cuda.max_memory_reserved(dev)
    if peak_alloc > 0 or peak_res > 0:
        end_alloc = torch.cuda.memory_allocated(dev)
        end_res = torch.cuda.memory_reserved(dev)
        print(
            f"\n[CUDA VRAM] {request.node.name}: "
            f"peak_alloc={peak_alloc / _MIB:.2f} MiB | "
            f"peak_reserved={peak_res / _MIB:.2f} MiB | "
            f"end_alloc={end_alloc / _MIB:.2f} MiB | "
            f"end_reserved={end_res / _MIB:.2f} MiB"
        )
        gc.collect()
        torch.cuda.empty_cache()


def pytest_terminal_summary(
    terminalreporter: Any,
    exitstatus: int,
    config: pytest.Config,
) -> None:
    """Print consolidated per-test hardware telemetry table when --telemetry is passed."""
    del exitstatus
    if not config.getoption("--telemetry", default=False):
        return
    records: list[dict[str, Any]] = getattr(config, "_hardware_telemetry_records", [])
    if not records:
        return

    has_cuda = torch.cuda.is_available()
    terminalreporter.write_sep("=", "Hardware Telemetry Summary (--telemetry)")
    if has_cuda:
        header = (
            f"{'Test':<58} {'Time(s)':>8} {'RSS Δ(MiB)':>11} "
            f"{'CPU Peak(MiB)':>14} {'VRAM Peak(MiB)':>15} {'VRAM Res(MiB)':>14}"
        )
    else:
        header = f"{'Test':<68} {'Time(s)':>8} {'RSS Δ(MiB)':>11} {'CPU Peak(MiB)':>14}"
    terminalreporter.write_line(header)
    terminalreporter.write_line("-" * len(header))

    total_time = 0.0
    max_cpu_peak = 0.0
    max_vram_peak = 0.0
    max_vram_res = 0.0
    rss_deltas: list[float] = []

    for rec in records:
        name = str(rec["nodeid"])
        max_len = 58 if has_cuda else 68
        if len(name) > max_len:
            name = "..." + name[-(max_len - 3) :]
        wall = float(rec["wall_time_s"])
        cpu_peak = float(rec["peak_cpu_alloc_mb"])
        rss_val = rec["cpu_rss_delta_mb"]
        rss_str = f"{float(rss_val):+11.2f}" if rss_val is not None else f"{'n/a':>11}"
        if rss_val is not None:
            rss_deltas.append(float(rss_val))
        total_time += wall
        max_cpu_peak = max(max_cpu_peak, cpu_peak)

        if has_cuda:
            vp = float(rec["peak_vram_mb"])
            vr = float(rec["reserved_vram_mb"])
            max_vram_peak = max(max_vram_peak, vp)
            max_vram_res = max(max_vram_res, vr)
            terminalreporter.write_line(
                f"{name:<58} {wall:8.2f} {rss_str} {cpu_peak:14.2f} {vp:15.2f} {vr:14.2f}"
            )
        else:
            terminalreporter.write_line(f"{name:<68} {wall:8.2f} {rss_str} {cpu_peak:14.2f}")

    terminalreporter.write_line("-" * len(header))
    net_rss = f"{sum(rss_deltas):+11.2f}" if rss_deltas else f"{'n/a':>11}"
    if has_cuda:
        terminalreporter.write_line(
            f"{'TOTAL / SESSION PEAK':<58} {total_time:8.2f} {net_rss} "
            f"{max_cpu_peak:14.2f} {max_vram_peak:15.2f} {max_vram_res:14.2f}"
        )
    else:
        terminalreporter.write_line(
            f"{'TOTAL / SESSION PEAK':<68} {total_time:8.2f} {net_rss} {max_cpu_peak:14.2f}"
        )
