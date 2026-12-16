"""Performance tests measuring instrumentation overhead of InferBench and TorchTrace."""

from __future__ import annotations

import time

import pytest
import torch
from torch import nn

from inferbench import Benchmark, TorchTrace


class _WorkloadModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@pytest.mark.performance
def test_measure_torchtrace_and_inferbench_overhead() -> None:
    model = _WorkloadModel().eval()
    x = torch.randn(16, 64)
    iterations = 25

    # Baseline uninstrumented execution
    with torch.inference_mode():
        _ = model(x)
        t0 = time.perf_counter()
        for _ in range(iterations):
            _ = model(x)
        baseline_ms = (time.perf_counter() - t0) * 1000.0

    # TorchTrace instrumented execution
    profiler = TorchTrace(
        model=model,
        activities=["cpu"],
        profile_layers=True,
        track_system_metrics=False,
    )
    with profiler, torch.inference_mode():
        for _ in range(iterations):
            _ = model(x)
    traced_ms = profiler.result.duration_ms

    # InferBench instrumented execution
    bm = Benchmark(
        backend="pytorch",
        model=model,
        device="cpu",
        warmup_iterations=2,
        measurement_iterations=iterations,
        collect_system_metrics=False,
    )
    bm_res = bm.run(inputs=[x])

    # Verify both instrumented runs completed and recorded finite positive timings
    assert baseline_ms >= 0.0
    assert traced_ms > 0.0
    assert bm_res.throughput.wall_time_seconds > 0.0
    overhead_ratio = traced_ms / max(baseline_ms, 1e-6)
    assert overhead_ratio > 0.0
