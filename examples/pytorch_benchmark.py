"""Executable example: benchmarking a native PyTorch model with InferBench."""

from __future__ import annotations

import torch
from torch import nn

from inferbench import Benchmark


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(32, 128),
            nn.GELU(),
            nn.Linear(128, 32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    model = MLP()
    inputs = [torch.randn(4, 32)]

    benchmark = Benchmark(
        backend="pytorch",
        model=model,
        device="auto",
        precision="fp32",
        batch_size=4,
        warmup_iterations=3,
        measurement_iterations=20,
    )
    results = benchmark.run(inputs=inputs)
    print(results.report(format="text"))


if __name__ == "__main__":
    main()
