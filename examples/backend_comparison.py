"""Executable example: comparing two InferBench runs across latency, throughput, and memory."""

from __future__ import annotations

import torch
from torch import nn

from inferbench import Benchmark


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    model = TinyModel()

    run_b1 = Benchmark(
        backend="pytorch",
        model=model,
        device="cpu",
        batch_size=1,
        warmup_iterations=2,
        measurement_iterations=20,
    ).run(inputs=[torch.randn(1, 64)])

    run_b8 = Benchmark(
        backend="pytorch",
        model=model,
        device="cpu",
        batch_size=8,
        warmup_iterations=2,
        measurement_iterations=20,
    ).run(inputs=[torch.randn(8, 64)])

    comparison = run_b1.compare(run_b8)
    print(comparison.format_text())


if __name__ == "__main__":
    main()
