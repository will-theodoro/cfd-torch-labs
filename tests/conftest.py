"""Shared pytest fixtures, including lightweight CUDA VRAM monitoring and cleanup guards."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from dataclasses import dataclass

import pytest
import torch

_MIB = 1024.0 * 1024.0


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
            snap = CudaVramSnapshot(label=label, allocated_mib=0.0, reserved_mib=0.0, peak_allocated_mib=0.0, peak_reserved_mib=0.0)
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
    """Lightweight autouse CUDA telemetry & cache hygiene for any test that touches GPU memory."""
    if not torch.cuda.is_available():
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
