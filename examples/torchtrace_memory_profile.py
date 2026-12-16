"""Executable example: TorchTrace CPU RSS vs CUDA allocated/reserved memory profiling."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from inferbench import TorchTrace


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = nn.Sequential(
        nn.Linear(256, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
    ).to(device)
    model.eval()

    x = torch.randn(64, 256, device=device)

    out_dir = Path("profile_output")
    out_dir.mkdir(parents=True, exist_ok=True)
    mem_json = out_dir / "memory_profile_result.json"

    profiler = TorchTrace(
        model=model,
        activities=["cpu", "cuda"],
        record_shapes=True,
        profile_memory=True,
        track_system_metrics=True,
        sampling_interval_seconds=0.05,
    )
    with profiler, torch.inference_mode():
        for _ in range(10):
            _ = model(x)

    res = profiler.result
    res.save_json(mem_json)
    mem = res.memory

    print("Memory Breakdown (distinct metrics):")
    print(
        f"  Process RSS (current / peak) : {mem.process_rss_mb:.2f} / {mem.peak_process_rss_mb:.2f} MB"
    )
    print(
        f"  System Memory (avail / total): {mem.system_memory_available_mb:.2f} / "
        f"{mem.system_memory_total_mb:.2f} MB"
    )
    if mem.cuda_available:
        print(
            f"  CUDA Allocated (cur / peak)  : {mem.cuda_allocated_mb:.2f} / "
            f"{mem.cuda_peak_allocated_mb:.2f} MB"
        )
        print(
            f"  CUDA Reserved  (cur / peak)  : {mem.cuda_reserved_mb:.2f} / "
            f"{mem.cuda_peak_reserved_mb:.2f} MB"
        )
    else:
        print("  CUDA Memory                  : unavailable on this CPU-only host")
    print(f"Saved memory profile JSON: {mem_json}")


if __name__ == "__main__":
    main()
