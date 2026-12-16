"""Executable example: TorchTrace CPU profiling, layer hooks, Chrome trace, and overhead."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch import nn

from inferbench import TorchTrace


class SmallResidualBlock(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


def main() -> None:
    torch.manual_seed(42)
    model = SmallResidualBlock(dim=64).eval()
    x = torch.randn(16, 64)
    iterations = 20

    # Baseline uninstrumented execution
    with torch.inference_mode():
        _ = model(x)
        t0 = time.perf_counter()
        for _ in range(iterations):
            _ = model(x)
        unprofiled_ms = (time.perf_counter() - t0) * 1000.0

    out_dir = Path("profile_output")
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "cpu_profile.trace.json"
    result_path = out_dir / "cpu_profile_result.json"

    profiler = TorchTrace(
        model=model,
        activities=["cpu", "cuda"],
        record_shapes=True,
        profile_memory=True,
        profile_layers=True,
        trace_output_path=trace_path,
    )
    with profiler, torch.inference_mode():
        for _ in range(iterations):
            _ = model(x)

    res = profiler.result
    res.save_json(result_path)

    print(f"Unprofiled wall time : {unprofiled_ms:.3f} ms ({iterations} iters)")
    print(f"Profiled wall time   : {res.duration_ms:.3f} ms ({iterations} iters)")
    print(f"Overhead delta       : {res.duration_ms - unprofiled_ms:+.3f} ms")
    print(f"Active hooks after   : {sum(len(m._forward_hooks) for m in model.modules())}")
    print(f"Chrome trace saved   : {trace_path} ({trace_path.stat().st_size} bytes)")
    print(f"Profile JSON saved   : {result_path} ({result_path.stat().st_size} bytes)")
    print("\n" + profiler.report(format="text"))


if __name__ == "__main__":
    main()
