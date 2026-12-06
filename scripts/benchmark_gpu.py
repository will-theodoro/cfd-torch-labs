"""Cross-platform (Windows / Linux / macOS) CPU vs GPU (CUDA / Apple MPS) micro-benchmark."""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.utils.reproducibility import is_mps_available  # noqa: E402

N = 4096
REPS = 20
WARMUP = 5


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def benchmark(device: str, dtype: torch.dtype, n: int, reps: int) -> float:
    a = torch.randn((n, n), device=device, dtype=dtype)
    b = torch.randn((n, n), device=device, dtype=dtype)

    for _ in range(WARMUP):
        _ = a @ b

    _sync(device)
    start = time.perf_counter()
    for _ in range(reps):
        _ = a @ b
    _sync(device)

    end = time.perf_counter()
    return ((end - start) / reps) * 1000.0


def main() -> None:
    print(f"OS: {platform.system()} ({platform.machine()}) | PyTorch: {torch.__version__}")

    if torch.cuda.is_available():
        accel = "cuda"
        accel_name = torch.cuda.get_device_name(0)
    elif is_mps_available():
        accel = "mps"
        accel_name = "Apple Silicon Metal (MPS)"
    else:
        print("No GPU accelerator (CUDA or Apple MPS) detected; running CPU baseline only.")
        t_cpu = benchmark("cpu", torch.float32, N, reps=5)
        print(f"CPU (float32): {t_cpu:8.2f} ms")
        return

    print(f"Accelerator: {accel_name} ({accel})")
    print(f"Matrix multiplication {N}x{N} (mean of {REPS} runs)\n")

    t_cpu_fp32 = benchmark("cpu", torch.float32, N, reps=5)
    t_gpu_fp32 = benchmark(accel, torch.float32, N, reps=REPS)

    print(f"CPU (float32):         {t_cpu_fp32:8.2f} ms  (1.0x)")
    print(
        f"{accel.upper():4s} (float32):        {t_gpu_fp32:8.2f} ms  "
        f"({t_cpu_fp32 / t_gpu_fp32:.1f}x faster)"
    )

    if accel == "cuda":
        t_gpu_bf16 = benchmark("cuda", torch.bfloat16, N, reps=REPS)
        print(
            f"CUDA (bfloat16):       {t_gpu_bf16:8.2f} ms  "
            f"({t_cpu_fp32 / t_gpu_bf16:.1f}x faster)"
        )
    elif accel == "mps":
        t_gpu_fp16 = benchmark("mps", torch.float16, N, reps=REPS)
        print(
            f"MPS  (float16):        {t_gpu_fp16:8.2f} ms  "
            f"({t_cpu_fp32 / t_gpu_fp16:.1f}x faster)"
        )


if __name__ == "__main__":
    main()
