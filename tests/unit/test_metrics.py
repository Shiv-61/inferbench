"""Unit tests for inferbench.metrics modules."""

from __future__ import annotations

import builtins
from unittest.mock import patch

import numpy as np
import pytest

from inferbench.metrics.aggregation import aggregate_benchmark_metrics
from inferbench.metrics.gpu import collect_gpu_stats, is_nvml_available
from inferbench.metrics.latency import (
    aggregate_latency_metrics,
    compute_latency_summary,
    compute_tpot_ms,
)
from inferbench.metrics.memory import collect_memory_metrics
from inferbench.metrics.throughput import compute_throughput_metrics
from inferbench.metrics.tokens import compute_token_metrics
from inferbench.results.models import RequestResult


def test_latency_summary_values_and_percentiles() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    summary = compute_latency_summary(values)
    assert summary.count == 5
    assert summary.mean_ms == pytest.approx(30.0)
    assert summary.median_ms == pytest.approx(30.0)
    assert summary.min_ms == pytest.approx(10.0)
    assert summary.max_ms == pytest.approx(50.0)
    assert summary.std_ms == pytest.approx(float(np.std(values, ddof=1)))
    assert summary.p50_ms == pytest.approx(30.0)
    assert summary.p90_ms == pytest.approx(46.0)
    assert summary.p95_ms == pytest.approx(48.0)
    assert summary.p99_ms == pytest.approx(49.6)


def test_latency_summary_empty_and_single() -> None:
    empty = compute_latency_summary([])
    assert empty.count == 0
    assert empty.mean_ms == 0.0

    single = compute_latency_summary([12.5])
    assert single.count == 1
    assert single.std_ms == 0.0
    assert single.p99_ms == pytest.approx(12.5)


def test_tpot_calculation_requires_ttft_and_multiple_tokens() -> None:
    assert compute_tpot_ms(100.0, 10, None) is None
    assert compute_tpot_ms(100.0, 1, 20.0) is None
    assert compute_tpot_ms(100.0, None, 20.0) is None
    # (100 - 20) / (5 - 1) = 20.0 ms
    assert compute_tpot_ms(100.0, 5, 20.0) == pytest.approx(20.0)


def test_aggregate_latency_excludes_failed_requests() -> None:
    reqs = [
        RequestResult(request_id="1", success=True, e2e_latency_ms=10.0, model_latency_ms=8.0),
        RequestResult(request_id="2", success=True, e2e_latency_ms=30.0, model_latency_ms=26.0),
        RequestResult(request_id="3", success=False, error="timeout", e2e_latency_ms=5000.0),
    ]
    metrics = aggregate_latency_metrics(reqs)
    assert metrics.e2e.count == 2
    assert metrics.mean_ms == pytest.approx(20.0)
    assert metrics.model_execution is not None
    assert metrics.model_execution.mean_ms == pytest.approx(17.0)


def test_throughput_uses_actual_wall_time_not_latency_inverse() -> None:
    # Suppose 4 concurrent requests each take 100ms, wall time is 0.1s -> 40 req/s (not 10 req/s).
    reqs = [
        RequestResult(
            request_id=str(i),
            success=True,
            e2e_latency_ms=100.0,
            input_tokens=10,
            output_tokens=20,
        )
        for i in range(4)
    ] + [RequestResult(request_id="fail", success=False, error="boom", e2e_latency_ms=50.0)]

    tp = compute_throughput_metrics(reqs, wall_time_seconds=0.1)
    assert tp.total_requests == 5
    assert tp.completed_requests == 4
    assert tp.failed_requests == 1
    assert tp.requests_per_second == pytest.approx(40.0)
    assert tp.input_tokens_per_second == pytest.approx(400.0)
    assert tp.output_tokens_per_second == pytest.approx(800.0)
    assert tp.total_tokens_per_second == pytest.approx(1200.0)


def test_token_metrics_do_not_fabricate_missing_counts() -> None:
    reqs = [
        RequestResult(request_id="1", success=True, e2e_latency_ms=50.0),
        RequestResult(request_id="2", success=True, e2e_latency_ms=50.0),
    ]
    tok = compute_token_metrics(reqs, wall_time_seconds=0.1)
    assert tok.total_input_tokens == 0
    assert tok.total_output_tokens == 0
    assert tok.mean_input_tokens_per_request is None
    assert tok.mean_output_tokens_per_request is None
    assert tok.aggregate_output_tokens_per_sec is None
    assert tok.any_estimated is False


def test_token_metrics_estimated_flag_and_rates() -> None:
    reqs = [
        RequestResult(
            request_id="1",
            success=True,
            e2e_latency_ms=500.0,
            model_latency_ms=500.0,
            input_tokens=10,
            output_tokens=25,
            tokens_estimated=True,
        ),
        RequestResult(
            request_id="2",
            success=True,
            e2e_latency_ms=1000.0,
            model_latency_ms=1000.0,
            input_tokens=20,
            output_tokens=50,
            tokens_estimated=False,
        ),
    ]
    tok = compute_token_metrics(reqs, wall_time_seconds=1.0)
    assert tok.total_input_tokens == 30
    assert tok.total_output_tokens == 75
    assert tok.any_estimated is True
    assert tok.per_request_output_tokens_per_sec_mean == pytest.approx(50.0)
    assert tok.aggregate_output_tokens_per_sec == pytest.approx(75.0)


def test_aggregate_benchmark_metrics() -> None:
    reqs = [
        RequestResult(
            request_id="1",
            success=True,
            e2e_latency_ms=100.0,
            ttft_ms=20.0,
            tpot_ms=10.0,
            itl_ms=[9.5, 10.5],
            input_tokens=5,
            output_tokens=9,
        )
    ]
    lat, tp, tok = aggregate_benchmark_metrics(reqs, wall_time_seconds=0.2)
    assert lat.ttft is not None and lat.ttft.mean_ms == pytest.approx(20.0)
    assert lat.itl is not None and lat.itl.count == 2
    assert tp.requests_per_second == pytest.approx(5.0)
    assert tok.total_tokens == 14


def test_memory_metrics_cpu_and_system_distinction() -> None:
    mem = collect_memory_metrics()
    assert mem.process_rss_mb > 0.0
    assert mem.peak_process_rss_mb >= mem.process_rss_mb
    assert mem.system_memory_total_mb >= mem.process_rss_mb
    assert mem.system_memory_available_mb > 0.0


def test_gpu_stats_graceful_when_pynvml_missing() -> None:
    real_import = builtins.__import__

    def _fake_import(name: str, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name == "pynvml":
            raise ImportError("No pynvml")
        return real_import(name, *args, **kwargs)

    with patch.object(builtins, "__import__", side_effect=_fake_import):
        assert is_nvml_available() is False
        stats = collect_gpu_stats(use_nvml=True)
        assert isinstance(stats, list)


def test_gpu_stats_mocked_nvml_and_shutdown() -> None:
    import sys
    import types

    shutdown_called = False

    def _shutdown() -> None:
        nonlocal shutdown_called
        shutdown_called = True

    fake_nvml = types.SimpleNamespace(
        NVML_TEMPERATURE_GPU=0,
        nvmlInit=lambda: None,
        nvmlShutdown=_shutdown,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda idx: f"handle-{idx}",
        nvmlDeviceGetName=lambda h: b"Mock GPU T4",
        nvmlDeviceGetUtilizationRates=lambda h: types.SimpleNamespace(gpu=42, memory=55),
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(
            used=1024 * 1024 * 512, total=1024 * 1024 * 4096
        ),
        nvmlDeviceGetTemperature=lambda h, sensor: 61,
        nvmlDeviceGetPowerUsage=lambda h: 75000,
    )

    with patch.dict(sys.modules, {"pynvml": fake_nvml}):
        assert is_nvml_available() is True
        stats = collect_gpu_stats(use_nvml=True)
        assert len(stats) == 1
        assert stats[0].name == "Mock GPU T4"
        assert stats[0].utilization_percent == 42.0
        assert stats[0].memory_used_mb == pytest.approx(512.0)
        assert stats[0].temperature_celsius == 61.0
        assert stats[0].power_watts == pytest.approx(75.0)
        assert stats[0].source == "pynvml"
        assert shutdown_called is True


def test_gpu_stats_mocked_torch_cuda_fallback() -> None:
    import torch

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "device_count", return_value=1),
        patch.object(torch.cuda, "get_device_name", return_value="Mock CUDA Device"),
        patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(1024 * 1024 * 2048, 1024 * 1024 * 4096),
        ),
    ):
        stats = collect_gpu_stats(use_nvml=False)
        assert len(stats) == 1
        assert stats[0].name == "Mock CUDA Device"
        assert stats[0].source == "torch.cuda"
        assert stats[0].memory_used_mb == pytest.approx(2048.0)
        assert stats[0].memory_utilization_percent == pytest.approx(50.0)
