"""Unified metrics aggregation across benchmark request samples."""

from __future__ import annotations

from collections.abc import Sequence

from inferbench.metrics.latency import aggregate_latency_metrics
from inferbench.metrics.throughput import compute_throughput_metrics
from inferbench.metrics.tokens import compute_token_metrics
from inferbench.results.models import (
    LatencyMetrics,
    RequestResult,
    ThroughputMetrics,
    TokenMetrics,
)


def aggregate_benchmark_metrics(
    results: Sequence[RequestResult],
    wall_time_seconds: float,
) -> tuple[LatencyMetrics, ThroughputMetrics, TokenMetrics]:
    """Aggregate latency, throughput, and token metrics from request samples."""
    latency = aggregate_latency_metrics(results)
    throughput = compute_throughput_metrics(results, wall_time_seconds)
    tokens = compute_token_metrics(results, wall_time_seconds)
    return latency, throughput, tokens
