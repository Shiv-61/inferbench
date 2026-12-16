"""Unit tests for optional Prometheus metrics exporter."""

from __future__ import annotations

import builtins
from typing import Any
from unittest.mock import patch

import pytest

from inferbench.core.exceptions import DependencyError
from inferbench.monitoring.prometheus import PrometheusExporter
from inferbench.results.models import BenchmarkResult, RequestResult


def test_prometheus_exporter_records_bounded_metrics() -> None:
    exporter = PrometheusExporter()

    with exporter.track_active("openai_api", "gpt-4o-mini"):
        active = exporter.registry.get_sample_value(
            "inferbench_active_requests",
            {"backend": "openai_api", "model": "gpt-4o-mini"},
        )
        assert active == 1.0

    res = BenchmarkResult(
        backend="openai_api",
        model="gpt-4o-mini",
        requests=[
            RequestResult(
                request_id="secret-req-id-999",
                success=True,
                e2e_latency_ms=250.0,
                ttft_ms=50.0,
                input_tokens=10,
                output_tokens=20,
            ),
            RequestResult(
                request_id="secret-req-id-1000",
                success=False,
                error="RateLimitError: too fast",
                e2e_latency_ms=100.0,
            ),
        ],
    )
    exporter.record_benchmark_result(res)

    payload = exporter.generate_latest().decode("utf-8")
    assert "inferbench_requests_total" in payload
    assert "inferbench_request_duration_seconds" in payload
    assert "inferbench_input_tokens_total" in payload
    assert "inferbench_output_tokens_total" in payload
    assert "inferbench_time_to_first_token_seconds" in payload
    assert "inferbench_active_requests" in payload
    assert "inferbench_errors_total" in payload
    # Unbounded request_id must never appear in exported metrics
    assert "secret-req-id" not in payload


def test_prometheus_missing_dependency_error() -> None:
    real_import = builtins.__import__

    def _no_prom(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "prometheus_client":
            raise ImportError("No prometheus_client")
        return real_import(name, *args, **kwargs)

    with (
        patch.object(builtins, "__import__", side_effect=_no_prom),
        pytest.raises(DependencyError, match='pip install "inferbench\\[prometheus\\]"'),
    ):
        PrometheusExporter()
