"""Wall-clock throughput metric calculations."""

from __future__ import annotations

from collections.abc import Sequence

from inferbench.results.models import RequestResult, ThroughputMetrics


def compute_throughput_metrics(
    results: Sequence[RequestResult],
    wall_time_seconds: float,
) -> ThroughputMetrics:
    """Compute request and token throughput over the actual wall-clock benchmark window."""
    total_requests = len(results)
    completed = [r for r in results if r.success]
    completed_count = len(completed)
    failed_count = total_requests - completed_count

    safe_wall = max(0.0, float(wall_time_seconds))
    rps = (completed_count / safe_wall) if safe_wall > 0.0 else 0.0

    input_counts = [r.input_tokens for r in completed if r.input_tokens is not None]
    output_counts = [r.output_tokens for r in completed if r.output_tokens is not None]

    input_tps: float | None = None
    output_tps: float | None = None
    total_tps: float | None = None

    if safe_wall > 0.0:
        if input_counts:
            input_tps = sum(input_counts) / safe_wall
        if output_counts:
            output_tps = sum(output_counts) / safe_wall
        if input_counts or output_counts:
            total_tps = (sum(input_counts) + sum(output_counts)) / safe_wall

    return ThroughputMetrics(
        wall_time_seconds=safe_wall,
        total_requests=total_requests,
        completed_requests=completed_count,
        failed_requests=failed_count,
        requests_per_second=rps,
        input_tokens_per_second=input_tps,
        output_tokens_per_second=output_tps,
        total_tokens_per_second=total_tps,
    )
