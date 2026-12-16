"""Automated integration tests for real PyTorch CPU benchmarking and CUDA sync behavior."""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from inferbench import Benchmark
from inferbench.backends.pytorch import PyTorchBackend
from inferbench.core.config import BackendConfig
from inferbench.core.interfaces import InferenceRequest
from inferbench.results.storage import load_benchmark_result


class _LocalBenchmarkNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 8),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_real_pytorch_cpu_benchmark_roundtrip_and_metrics(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = _LocalBenchmarkNet()
    model.eval()

    with torch.inference_mode():
        inputs = [torch.randn(4, 32), torch.randn(4, 32)]

    warmup_iters = 4
    measured_iters = 15

    bm = Benchmark(
        backend="pytorch",
        model=model,
        device="cpu",
        precision="fp32",
        batch_size=4,
        warmup_iterations=warmup_iters,
        measurement_iterations=measured_iters,
    )
    result = bm.run(inputs=inputs)

    # Warm-up iterations must be excluded from measured sample count.
    assert len(result.requests) == measured_iters
    assert result.throughput.total_requests == measured_iters
    assert result.throughput.completed_requests == measured_iters
    assert result.throughput.failed_requests == 0

    # Real wall-clock latency & statistics
    lat = result.latency
    assert lat.e2e.count == measured_iters
    assert lat.min_ms > 0.0
    assert lat.min_ms <= lat.p50_ms <= lat.p95_ms <= lat.p99_ms <= lat.max_ms
    assert lat.median_ms == pytest.approx(lat.p50_ms)
    assert lat.mean_ms >= lat.min_ms and lat.mean_ms <= lat.max_ms

    # Throughput must match completed_requests / wall_time_seconds
    tp = result.throughput
    assert tp.wall_time_seconds > 0.0
    assert tp.requests_per_second == pytest.approx(measured_iters / tp.wall_time_seconds)

    # Configuration and environment metadata recorded
    assert result.backend == "pytorch"
    assert result.device == "cpu"
    assert result.precision == "fp32"
    assert result.batch_size == 4
    assert result.warmup_iterations == warmup_iters
    assert result.measurement_iterations == measured_iters
    assert result.environment.python_version != ""
    assert result.environment.torch_version is not None
    assert result.backend_metadata.parameter_count == sum(p.numel() for p in model.parameters())

    # Export to JSON and CSV and validate reload
    json_path = tmp_path / "bench.json"
    csv_path = tmp_path / "bench.csv"
    result.report(format="json", output_path=json_path)
    result.report(format="csv", output_path=csv_path)

    reloaded = load_benchmark_result(json_path)
    assert reloaded.run_id == result.run_id
    assert len(reloaded.requests) == measured_iters
    assert reloaded.latency.p95_ms == pytest.approx(result.latency.p95_ms)
    assert reloaded.throughput.requests_per_second == pytest.approx(tp.requests_per_second)

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["run_id"] == result.run_id
    assert float(rows[0]["latency_mean_ms"]) == pytest.approx(lat.mean_ms, rel=1e-3)
    assert float(rows[0]["latency_p99_ms"]) == pytest.approx(lat.p99_ms, rel=1e-3)
    assert float(rows[0]["requests_per_second"]) == pytest.approx(tp.requests_per_second, rel=1e-3)


def test_pytorch_backend_calls_cuda_synchronize_around_timed_region() -> None:
    model = _LocalBenchmarkNet()
    cfg = BackendConfig(backend="pytorch", device="cuda:0", precision="fp32", batch_size=2)
    backend = PyTorchBackend(cfg, model=model)

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.nn.Module, "to", return_value=model),
        patch.object(torch.Tensor, "to", side_effect=lambda *args, **kwargs: torch.randn(2, 32)),
        patch.object(torch.cuda, "synchronize") as mock_sync,
    ):
        backend.load()
        backend.generate(InferenceRequest(inputs=torch.randn(2, 32)))
        # Must synchronize before and after timed inference region
        assert mock_sync.call_count == 2
        mock_sync.assert_called_with("cuda:0")
        backend.unload()
