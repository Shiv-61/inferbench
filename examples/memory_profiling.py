"""Executable example: CPU and CUDA memory profiling with TorchTrace."""

from __future__ import annotations

import torch
from torch import nn

from inferbench import TorchTrace


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (
        nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
        )
        .to(device)
        .eval()
    )

    x = torch.randn(32, 256, device=device)

    profiler = TorchTrace(
        model=model,
        activities=["cpu", "cuda"],
        profile_memory=True,
        record_shapes=True,
        track_system_metrics=True,
    )
    with profiler, torch.inference_mode():
        for _ in range(5):
            _ = model(x)

    mem = profiler.result.memory
    print(f"Process RSS (MB): {mem.process_rss_mb:.2f} (peak={mem.peak_process_rss_mb:.2f})")
    print(
        f"System Memory Available / Total (MB): {mem.system_memory_available_mb:.1f} / {mem.system_memory_total_mb:.1f}"
    )
    if mem.cuda_available:
        print(
            f"CUDA Allocated / Peak (MB): {mem.cuda_allocated_mb:.2f} / {mem.cuda_peak_allocated_mb:.2f}"
        )
        print(
            f"CUDA Reserved / Peak (MB): {mem.cuda_reserved_mb:.2f} / {mem.cuda_peak_reserved_mb:.2f}"
        )
    else:
        print("CUDA unavailable on this host; CPU memory metrics captured.")


if __name__ == "__main__":
    main()
