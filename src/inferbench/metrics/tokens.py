"""Token accounting and per-request vs aggregate token generation metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from inferbench.results.models import RequestResult, TokenMetrics


def compute_token_metrics(
    results: Sequence[RequestResult],
    wall_time_seconds: float,
) -> TokenMetrics:
    """Compute token totals, averages, and generation rates without fabricating counts."""
    completed = [r for r in results if r.success]

    input_counts = [r.input_tokens for r in completed if r.input_tokens is not None]
    output_counts = [r.output_tokens for r in completed if r.output_tokens is not None]

    total_input = sum(input_counts)
    total_output = sum(output_counts)
    total_tokens = total_input + total_output

    mean_in = float(np.mean(input_counts)) if input_counts else None
    mean_out = float(np.mean(output_counts)) if output_counts else None

    per_req_speeds: list[float] = []
    for req in completed:
        if req.output_tokens is not None and req.output_tokens > 0:
            duration_s = (
                (req.model_latency_ms / 1000.0)
                if req.model_latency_ms is not None and req.model_latency_ms > 0.0
                else (req.e2e_latency_ms / 1000.0)
            )
            if duration_s > 0.0:
                per_req_speeds.append(req.output_tokens / duration_s)

    per_req_mean = float(np.mean(per_req_speeds)) if per_req_speeds else None
    aggregate_out_tps = (
        (total_output / wall_time_seconds) if (wall_time_seconds > 0.0 and output_counts) else None
    )
    any_estimated = any(
        r.tokens_estimated
        for r in completed
        if r.input_tokens is not None or r.output_tokens is not None
    )
    sources = sorted(
        {
            r.token_source
            for r in completed
            if (r.input_tokens is not None or r.output_tokens is not None)
            and r.token_source != "unavailable"
        }
    )

    return TokenMetrics(
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        total_tokens=total_tokens,
        requests_with_input_tokens=len(input_counts),
        requests_with_output_tokens=len(output_counts),
        mean_input_tokens_per_request=mean_in,
        mean_output_tokens_per_request=mean_out,
        per_request_output_tokens_per_sec_mean=per_req_mean,
        aggregate_output_tokens_per_sec=aggregate_out_tps,
        any_estimated=any_estimated,
        token_sources=sources,
    )
