"""End-to-end integration test with a locally initialized CPU PyTorch model."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from inferbench import Benchmark


class _SmallClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(16, 32),
            nn.GELU(),
            nn.Linear(32, 8),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def test_pytorch_cpu_benchmark_e2e_and_comparison(tmp_path: Path) -> None:
    model = _SmallClassifier()
    sample_inputs = [torch.randn(4, 16), torch.randn(4, 16)]

    bm_batch4 = Benchmark(
        backend="pytorch",
        model=model,
        device="cpu",
        precision="fp32",
        batch_size=4,
        warmup_iterations=2,
        measurement_iterations=8,
        collect_system_metrics=False,
    )
    res_b4 = bm_batch4.run(inputs=sample_inputs)

    assert res_b4.device == "cpu"
    assert res_b4.throughput.completed_requests == 8
    assert res_b4.throughput.failed_requests == 0
    assert res_b4.latency.mean_ms > 0.0
    assert res_b4.memory.process_rss_mb > 0.0

    html_file = tmp_path / "report.html"
    res_b4.report(format="html", output_path=html_file)
    assert html_file.exists()

    bm_batch1 = Benchmark(
        backend="pytorch",
        model=model,
        device="cpu",
        precision="fp32",
        batch_size=1,
        warmup_iterations=2,
        measurement_iterations=8,
        collect_system_metrics=False,
    )
    res_b1 = bm_batch1.run(inputs=[torch.randn(1, 16)])
    comp = res_b1.compare(res_b4)
    assert comp.lower_latency_run is not None
    assert "Mean Latency" in comp.format_text()
