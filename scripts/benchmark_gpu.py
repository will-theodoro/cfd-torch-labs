"""Simple GPU vs CPU matrix-multiplication micro-benchmark."""

from __future__ import annotations

import time

import torch

N = 4096
REPS = 20
WARMUP = 5


def benchmark(device: str, dtype: torch.dtype, n: int, reps: int) -> float:
    a = torch.randn((n, n), device=device, dtype=dtype)
    b = torch.randn((n, n), device=device, dtype=dtype)

    for _ in range(WARMUP):
        _ = a @ b

    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(reps):
        _ = a @ b

    if device == "cuda":
        torch.cuda.synchronize()

    end = time.perf_counter()
    return ((end - start) / reps) * 1000.0


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA is not available. Verify your PyTorch GPU installation.")
        return

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Matrix multiplication {N}x{N} (mean of {REPS} runs)\n")

    t_cpu_fp32 = benchmark("cpu", torch.float32, N, reps=5)
    t_gpu_fp32 = benchmark("cuda", torch.float32, N, reps=REPS)
    t_gpu_bf16 = benchmark("cuda", torch.bfloat16, N, reps=REPS)

    print(f"CPU (float32):  {t_cpu_fp32:8.2f} ms  (1.0x)")
    print(f"GPU (float32):  {t_gpu_fp32:8.2f} ms  ({t_cpu_fp32 / t_gpu_fp32:.1f}x faster)")
    print(f"GPU (bfloat16): {t_gpu_bf16:8.2f} ms  ({t_cpu_fp32 / t_gpu_bf16:.1f}x faster)")


if __name__ == "__main__":
    main()
