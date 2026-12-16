"""Executable example: genuine end-to-end PyTorch CPU inference benchmark.

Limitations of CPU benchmarking:
- CPU latency and throughput are sensitive to OS thread scheduling, CPU frequency scaling
  (turbo/throttling), background processes, and cache warmth.
- Small batch sizes on tiny models can be dominated by Python/PyTorch dispatch overhead
  rather than compute.
- Results should not be extrapolated directly to GPU execution profiles.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import torch
from torch import nn

from inferbench import Benchmark
from inferbench.results.storage import load_benchmark_result


class SmallFeedForwardNet(nn.Module):
    """Small locally initialized PyTorch neural network for CPU benchmarking."""

    def __init__(self, in_dim: int = 64, hidden_dim: int = 128, out_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    torch.manual_seed(42)
    model = SmallFeedForwardNet(in_dim=64, hidden_dim=128, out_dim=16)
    model.eval()

    batch_size = 8
    with torch.inference_mode():
        synthetic_inputs = [
            torch.randn(batch_size, 64, dtype=torch.float32),
            torch.randn(batch_size, 64, dtype=torch.float32),
        ]

    benchmark = Benchmark(
        backend="pytorch",
        model=model,
        device="cpu",
        precision="fp32",
        batch_size=batch_size,
        warmup_iterations=5,
        measurement_iterations=30,
        collect_system_metrics=True,
    )

    result = benchmark.run(inputs=synthetic_inputs)
    print(result.report(format="text"))

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir)
        json_path = out_dir / "cpu_benchmark.json"
        csv_path = out_dir / "cpu_benchmark.csv"

        result.report(format="json", output_path=json_path)
        result.report(format="csv", output_path=csv_path)

        reloaded = load_benchmark_result(json_path)
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))

        print("\nExport Validation:")
        print(f"  JSON reloaded run_id : {reloaded.run_id} (requests={len(reloaded.requests)})")
        print(
            f"  CSV row mean_ms      : {csv_rows[0]['latency_mean_ms']} | "
            f"p50={csv_rows[0]['latency_p50_ms']} | p95={csv_rows[0]['latency_p95_ms']} | "
            f"p99={csv_rows[0]['latency_p99_ms']} | rps={csv_rows[0]['requests_per_second']}"
        )


if __name__ == "__main__":
    main()
