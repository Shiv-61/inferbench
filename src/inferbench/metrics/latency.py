"""Latency statistical calculations and LLM token-timing metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from inferbench.results.models import LatencyMetrics, LatencySummary, RequestResult


def compute_latency_summary(values_ms: Sequence[float]) -> LatencySummary:
    """Compute descriptive statistics and percentiles (in ms) for a latency series.

    Uses sample standard deviation (ddof=1) when more than one sample is present.
    """
    if not values_ms:
        return LatencySummary(count=0)

    arr = np.asarray(values_ms, dtype=np.float64)
    count = int(arr.size)
    std_val = float(np.std(arr, ddof=1)) if count > 1 else 0.0
    p50, p90, p95, p99 = np.percentile(arr, [50.0, 90.0, 95.0, 99.0])

    return LatencySummary(
        count=count,
        mean_ms=float(np.mean(arr)),
        median_ms=float(np.median(arr)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        std_ms=std_val,
        p50_ms=float(p50),
        p90_ms=float(p90),
        p95_ms=float(p95),
        p99_ms=float(p99),
    )


def compute_tpot_ms(
    total_latency_ms: float,
    output_tokens: int | None,
    ttft_ms: float | None,
) -> float | None:
    """Compute Time Per Output Token (TPOT) after the first generated token.

    Returns ``None`` when ``ttft_ms`` is unavailable or ``output_tokens <= 1``.
    """
    if ttft_ms is None or output_tokens is None or output_tokens <= 1:
        return None
    post_first_ms = max(0.0, total_latency_ms - ttft_ms)
    return post_first_ms / float(output_tokens - 1)


def aggregate_latency_metrics(results: Sequence[RequestResult]) -> LatencyMetrics:
    """Aggregate latency metrics across successful RequestResult entries."""
    successful = [r for r in results if r.success]
    e2e_values = [r.e2e_latency_ms for r in successful]
    e2e_summary = compute_latency_summary(e2e_values)

    model_values = [r.model_latency_ms for r in successful if r.model_latency_ms is not None]
    model_summary = compute_latency_summary(model_values) if model_values else None

    queue_values = [r.queue_delay_ms for r in successful if r.queue_delay_ms > 0.0]
    queue_summary = compute_latency_summary(queue_values) if queue_values else None

    ttft_records = [r for r in successful if r.ttft_ms is not None]
    ttft_values = [float(r.ttft_ms) for r in ttft_records if r.ttft_ms is not None]
    ttft_summary = compute_latency_summary(ttft_values) if ttft_values else None
    ttft_estimated = any(r.ttft_estimated for r in ttft_records)

    tpot_values = [r.tpot_ms for r in successful if r.tpot_ms is not None]
    tpot_summary = compute_latency_summary(tpot_values) if tpot_values else None

    itl_values = [val for r in successful for val in r.itl_ms]
    itl_summary = compute_latency_summary(itl_values) if itl_values else None

    return LatencyMetrics(
        mean_ms=e2e_summary.mean_ms,
        median_ms=e2e_summary.median_ms,
        min_ms=e2e_summary.min_ms,
        max_ms=e2e_summary.max_ms,
        std_ms=e2e_summary.std_ms,
        p50_ms=e2e_summary.p50_ms,
        p90_ms=e2e_summary.p90_ms,
        p95_ms=e2e_summary.p95_ms,
        p99_ms=e2e_summary.p99_ms,
        e2e=e2e_summary,
        model_execution=model_summary,
        queue_delay=queue_summary,
        ttft=ttft_summary,
        ttft_estimated=ttft_estimated,
        tpot=tpot_summary,
        itl=itl_summary,
    )
