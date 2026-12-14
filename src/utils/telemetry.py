"""Lightweight CPU/RAM and CUDA/VRAM hardware telemetry with zero mandatory dependencies.

Uses Python standard library (``time``, ``tracemalloc``, ``json``, ``platform``, ``ctypes``)
plus ``torch.cuda`` (with optional ``psutil`` RSS fallback when installed).
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import torch

try:
    import psutil as _psutil
except ImportError:  # pragma: no cover - optional dependency
    _psutil = None

_MIB = 1024.0 * 1024.0
_TRACEMALLOC_OWNERS = 0


def _get_windows_rss_mb() -> float | None:
    """Query current process WorkingSetSize via Win32 K32GetProcessMemoryInfo (stdlib ctypes)."""
    if sys.platform != "win32":
        return None
    try:

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetCurrentProcess()
        ok = kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if ok:
            return float(counters.WorkingSetSize) / _MIB
    except Exception:  # pragma: no cover - platform-specific fallback
        return None
    return None


def _get_linux_proc_rss_mb() -> float | None:
    """Read current VmRSS from /proc/self/status on Linux (stdlib only)."""
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return None
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return float(parts[1]) / 1024.0  # KiB -> MiB
    except Exception:  # pragma: no cover - platform-specific fallback
        return None
    return None


def _get_posix_rusage_rss_mb() -> float | None:
    """Fallback peak RSS via POSIX resource.getrusage when current RSS APIs are unavailable."""
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        if sys.platform == "darwin":
            return float(usage.ru_maxrss) / _MIB  # macOS reports bytes
        return float(usage.ru_maxrss) / 1024.0  # Linux/BSD report KiB
    except Exception:  # pragma: no cover - not available on Windows
        return None


def get_process_rss_mb() -> float | None:
    """Return current process Resident Set Size (RSS) in MiB, or None if unavailable."""
    if _psutil is not None:
        try:
            return float(_psutil.Process(os.getpid()).memory_info().rss) / _MIB
        except Exception:  # pragma: no cover
            pass
    if sys.platform == "win32":
        return _get_windows_rss_mb()
    rss = _get_linux_proc_rss_mb()
    if rss is not None:
        return rss
    return _get_posix_rusage_rss_mb()


def _linear_slope(xs: list[float], ys: list[float]) -> float:
    """Ordinary least-squares slope dy/dx for >= 2 samples (returns 0.0 for degenerate x)."""
    n = len(xs)
    if n < 2:
        return 0.0
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom <= 0.0:
        return 0.0
    numer = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
    return float(numer / denom)


def _format_dtype(dtype: torch.dtype | str | None) -> str:
    if dtype is None:
        return "unknown"
    if isinstance(dtype, torch.dtype):
        return str(dtype).replace("torch.", "")
    return str(dtype)


class HardwareTelemetry:
    """Context manager measuring CPU wall time, tracemalloc peak, process RSS, and CUDA VRAM.

    Designed for zero per-batch overhead: synchronizes CUDA only at enter/exit (and never
    forces extra synchronizations inside mini-batch loops).
    """

    def __init__(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str | None = None,
        label: str = "run",
        *,
        track_tracemalloc: bool = True,
        reset_cuda_peak: bool = True,
        monotonic_min_epochs: int = 4,
        monotonic_slope_threshold_mb: float = 0.5,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device
        self.dtype_str = _format_dtype(dtype)
        self.label = str(label)
        self.track_tracemalloc = bool(track_tracemalloc)
        self.reset_cuda_peak = bool(reset_cuda_peak)
        self.monotonic_min_epochs = int(monotonic_min_epochs)
        self.monotonic_slope_threshold_mb = float(monotonic_slope_threshold_mb)

        self._use_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self._cuda_device = self.device if self._use_cuda else None
        self._active = False
        self._started_tracemalloc = False
        self._t0: float = 0.0
        self._start_rss_mb: float | None = None
        self._start_alloc_mb: float | None = None
        self._num_epochs_override: int | None = None

        self.epoch_samples: list[dict[str, Any]] = []
        self.stages: dict[str, dict[str, Any]] = {}
        self.report: dict[str, Any] = {}

    @property
    def is_active(self) -> bool:
        """Whether this telemetry session is currently running."""
        return self._active

    def set_num_epochs(self, num_epochs: int) -> None:
        """Record total epochs executed so ``ms_per_epoch`` is computed accurately."""
        self._num_epochs_override = max(int(num_epochs), 0)

    def start(self) -> HardwareTelemetry:
        """Begin resource measurement window."""
        global _TRACEMALLOC_OWNERS
        self._active = True
        self.epoch_samples = []
        self.stages = {}
        self.report = {}
        self._start_rss_mb = get_process_rss_mb()

        if self.track_tracemalloc:
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                self._started_tracemalloc = True
                _TRACEMALLOC_OWNERS += 1
                self._start_alloc_mb = 0.0
            else:
                self._started_tracemalloc = False
                cur_bytes, _ = tracemalloc.get_traced_memory()
                self._start_alloc_mb = float(cur_bytes) / _MIB

        if self._use_cuda and self._cuda_device is not None:
            torch.cuda.synchronize(self._cuda_device)
            if self.reset_cuda_peak:
                torch.cuda.reset_peak_memory_stats(self._cuda_device)

        self._t0 = time.perf_counter()
        return self

    def record_epoch(self, epoch: int, *, sync_cuda: bool = False) -> dict[str, Any]:
        """Sample RSS, Python allocation, and CUDA VRAM at epoch boundary (no forced sync)."""
        elapsed_s = time.perf_counter() - self._t0
        rss_mb = get_process_rss_mb()
        cpu_alloc_mb: float | None = None
        if self.track_tracemalloc and tracemalloc.is_tracing():
            cur_bytes, _ = tracemalloc.get_traced_memory()
            cpu_alloc_mb = round(float(cur_bytes) / _MIB, 4)

        sample: dict[str, Any] = {
            "epoch": int(epoch),
            "elapsed_s": round(elapsed_s, 4),
            "cpu_rss_mb": round(rss_mb, 4) if rss_mb is not None else None,
            "cpu_alloc_mb": cpu_alloc_mb,
        }
        if self._use_cuda and self._cuda_device is not None:
            if sync_cuda:
                torch.cuda.synchronize(self._cuda_device)
            sample["vram_allocated_mb"] = round(
                float(torch.cuda.memory_allocated(self._cuda_device)) / _MIB, 4
            )
            sample["vram_reserved_mb"] = round(
                float(torch.cuda.memory_reserved(self._cuda_device)) / _MIB, 4
            )
            sample["peak_vram_mb"] = round(
                float(torch.cuda.max_memory_allocated(self._cuda_device)) / _MIB, 4
            )
            sample["reserved_vram_mb"] = round(
                float(torch.cuda.max_memory_reserved(self._cuda_device)) / _MIB, 4
            )
        self.epoch_samples.append(sample)
        return sample

    def record_stage(self, name: str, stage_report: dict[str, Any]) -> None:
        """Attach a nested stage report (e.g. ``train`` or ``eval_aposteriori``)."""
        self.stages[str(name)] = dict(stage_report)

    def stop(self) -> dict[str, Any]:
        """Finish measurement window and compute final hardware telemetry report."""
        global _TRACEMALLOC_OWNERS
        if not self._active and self.report:
            return self.report
        self._active = False
        peak_vram_mb = 0.0
        reserved_vram_mb = 0.0
        end_vram_allocated_mb = 0.0
        end_vram_reserved_mb = 0.0
        gpu_name: str | None = None
        cuda_version: str | None = None

        if self._use_cuda and self._cuda_device is not None:
            torch.cuda.synchronize(self._cuda_device)
            peak_vram_mb = float(torch.cuda.max_memory_allocated(self._cuda_device)) / _MIB
            reserved_vram_mb = float(torch.cuda.max_memory_reserved(self._cuda_device)) / _MIB
            end_vram_allocated_mb = float(torch.cuda.memory_allocated(self._cuda_device)) / _MIB
            end_vram_reserved_mb = float(torch.cuda.memory_reserved(self._cuda_device)) / _MIB
            gpu_name = torch.cuda.get_device_name(self._cuda_device)
            cuda_version = torch.version.cuda

        wall_time_s = time.perf_counter() - self._t0
        end_rss_mb = get_process_rss_mb()
        cpu_rss_delta_mb: float | None = None
        if self._start_rss_mb is not None and end_rss_mb is not None:
            cpu_rss_delta_mb = end_rss_mb - self._start_rss_mb

        peak_cpu_alloc_mb = 0.0
        if self.track_tracemalloc and tracemalloc.is_tracing():
            cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
            if self._started_tracemalloc:
                peak_cpu_alloc_mb = float(peak_bytes) / _MIB
                _TRACEMALLOC_OWNERS = max(_TRACEMALLOC_OWNERS - 1, 0)
                if _TRACEMALLOC_OWNERS == 0:
                    tracemalloc.stop()
            else:
                # Nested inside an outer tracemalloc session: report net peak above entry baseline
                base_mb = self._start_alloc_mb or 0.0
                peak_cpu_alloc_mb = max(
                    (float(peak_bytes) / _MIB) - base_mb,
                    (float(cur_bytes) / _MIB) - base_mb,
                    0.0,
                )

        # Epoch-level leak heuristics
        rss_pairs = [
            (float(s["epoch"]), float(s["cpu_rss_mb"]))
            for s in self.epoch_samples
            if s.get("cpu_rss_mb") is not None
        ]
        rss_slope_mb_per_epoch: float | None = None
        cpu_rss_monotonic_growth = False
        if len(rss_pairs) >= 2:
            xs = [p[0] for p in rss_pairs]
            ys = [p[1] for p in rss_pairs]
            rss_slope_mb_per_epoch = _linear_slope(xs, ys)
            if len(ys) >= self.monotonic_min_epochs:
                non_decreasing = all(ys[i + 1] >= ys[i] for i in range(len(ys) - 1))
                net_growth = ys[-1] - ys[0]
                cpu_rss_monotonic_growth = bool(
                    non_decreasing
                    and net_growth > 0.0
                    and rss_slope_mb_per_epoch >= self.monotonic_slope_threshold_mb
                )

        epochs_count = (
            self._num_epochs_override
            if self._num_epochs_override is not None
            else len(self.epoch_samples)
        )
        ms_per_epoch: float | None = (
            (wall_time_s * 1000.0) / epochs_count if epochs_count > 0 else None
        )

        report: dict[str, Any] = {
            "label": self.label,
            "device": str(self.device),
            "dtype": self.dtype_str,
            "gpu_name": gpu_name,
            "cuda_version": cuda_version,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "psutil_available": _psutil is not None,
            "wall_time_s": round(wall_time_s, 4),
            "epochs_recorded": epochs_count,
            "ms_per_epoch": round(ms_per_epoch, 4) if ms_per_epoch is not None else None,
            "peak_vram_mb": round(peak_vram_mb, 4),
            "reserved_vram_mb": round(reserved_vram_mb, 4),
            "end_vram_allocated_mb": round(end_vram_allocated_mb, 4),
            "end_vram_reserved_mb": round(end_vram_reserved_mb, 4),
            "peak_cpu_alloc_mb": round(peak_cpu_alloc_mb, 4),
            "cpu_rss_start_mb": (
                round(self._start_rss_mb, 4) if self._start_rss_mb is not None else None
            ),
            "cpu_rss_end_mb": round(end_rss_mb, 4) if end_rss_mb is not None else None,
            "cpu_rss_delta_mb": (
                round(cpu_rss_delta_mb, 4) if cpu_rss_delta_mb is not None else None
            ),
            "rss_slope_mb_per_epoch": (
                round(rss_slope_mb_per_epoch, 6) if rss_slope_mb_per_epoch is not None else None
            ),
            "cpu_rss_monotonic_growth": cpu_rss_monotonic_growth,
        }
        if self.epoch_samples:
            report["epoch_samples"] = list(self.epoch_samples)
        if self.stages:
            report["stages"] = dict(self.stages)

        self.report = report
        return report

    def __enter__(self) -> HardwareTelemetry:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def format_summary(self, report: dict[str, Any] | None = None) -> str:
        """Format a compact 1-line training/evaluation hardware telemetry summary."""
        rep = self.report if report is None else report
        dev_str = str(rep.get("device", self.device))
        if rep.get("gpu_name"):
            dev_str = f"{dev_str} ({rep['gpu_name']})"
        wall = float(rep.get("wall_time_s", 0.0))
        ms_ep = rep.get("ms_per_epoch")
        time_part = f"{wall:.2f}s ({ms_ep:.1f} ms/ep)" if ms_ep is not None else f"{wall:.2f}s"

        rss_delta = rep.get("cpu_rss_delta_mb")
        rss_str = f"{rss_delta:+.2f} MiB" if rss_delta is not None else "n/a"
        alloc_peak = float(rep.get("peak_cpu_alloc_mb", 0.0))

        parts = [
            f"[Hardware Telemetry:{rep.get('label', self.label)}]",
            f"device={dev_str}",
            f"dtype={rep.get('dtype', self.dtype_str)}",
            f"wall={time_part}",
            f"CPU alloc_peak={alloc_peak:.2f} MiB, RSS delta={rss_str}",
        ]
        if str(rep.get("device", "")).startswith("cuda") or float(rep.get("peak_vram_mb", 0.0)) > 0:
            parts.append(
                f"CUDA VRAM peak={float(rep.get('peak_vram_mb', 0.0)):.2f} MiB "
                f"(reserved={float(rep.get('reserved_vram_mb', 0.0)):.2f} MiB)"
            )
        return " | ".join(parts)


def save_telemetry(path: Path | str, report: dict[str, Any]) -> Path:
    """Serialize a hardware telemetry report dictionary to JSON (UTF-8)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out_path
