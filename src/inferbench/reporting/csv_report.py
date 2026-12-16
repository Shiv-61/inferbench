"""CSV report formatter suitable for spreadsheet analysis and comparisons."""

from __future__ import annotations

import csv
import io

from inferbench.core.exceptions import ReportingError
from inferbench.core.interfaces import BaseReporter
from inferbench.core.registry import REPORTER_REGISTRY
from inferbench.results.models import BenchmarkResult


@REPORTER_REGISTRY.register("csv")
class CSVReporter(BaseReporter):
    """Exports BenchmarkResult summary metrics as a structured CSV row."""

    format_name = "csv"

    def render(self, result: BenchmarkResult) -> str:
        if not isinstance(result, BenchmarkResult):
            raise ReportingError("CSVReporter expects a BenchmarkResult instance")

        buf = io.StringIO()
        writer = csv.writer(buf)
        headers = [
            "timestamp",
            "run_id",
            "backend",
            "model",
            "device",
            "precision",
            "batch_size",
            "concurrency",
            "warmup_iterations",
            "measurement_iterations",
            "completed_requests",
            "failed_requests",
            "wall_time_seconds",
            "requests_per_second",
            "latency_mean_ms",
            "latency_median_ms",
            "latency_min_ms",
            "latency_max_ms",
            "latency_std_ms",
            "latency_p50_ms",
            "latency_p90_ms",
            "latency_p95_ms",
            "latency_p99_ms",
            "ttft_mean_ms",
            "tpot_mean_ms",
            "total_input_tokens",
            "total_output_tokens",
            "output_tokens_per_second",
            "tokens_estimated",
            "process_rss_mb",
            "peak_process_rss_mb",
            "cuda_allocated_mb",
            "cuda_reserved_mb",
            "cuda_peak_allocated_mb",
            "cuda_peak_reserved_mb",
        ]
        row = [
            result.timestamp,
            result.run_id,
            result.backend,
            result.model or "",
            result.device,
            result.precision,
            result.batch_size,
            result.concurrency,
            result.warmup_iterations,
            result.measurement_iterations,
            result.throughput.completed_requests,
            result.throughput.failed_requests,
            f"{result.throughput.wall_time_seconds:.6f}",
            f"{result.throughput.requests_per_second:.4f}",
            f"{result.latency.mean_ms:.4f}",
            f"{result.latency.median_ms:.4f}",
            f"{result.latency.min_ms:.4f}",
            f"{result.latency.max_ms:.4f}",
            f"{result.latency.std_ms:.4f}",
            f"{result.latency.p50_ms:.4f}",
            f"{result.latency.p90_ms:.4f}",
            f"{result.latency.p95_ms:.4f}",
            f"{result.latency.p99_ms:.4f}",
            f"{result.latency.ttft.mean_ms:.4f}" if result.latency.ttft else "",
            f"{result.latency.tpot.mean_ms:.4f}" if result.latency.tpot else "",
            result.tokens.total_input_tokens,
            result.tokens.total_output_tokens,
            (
                f"{result.throughput.output_tokens_per_second:.4f}"
                if result.throughput.output_tokens_per_second is not None
                else ""
            ),
            result.tokens.any_estimated,
            f"{result.memory.process_rss_mb:.3f}",
            f"{result.memory.peak_process_rss_mb:.3f}",
            f"{result.memory.cuda_allocated_mb:.3f}",
            f"{result.memory.cuda_reserved_mb:.3f}",
            f"{result.memory.cuda_peak_allocated_mb:.3f}",
            f"{result.memory.cuda_peak_reserved_mb:.3f}",
        ]
        writer.writerow(headers)
        writer.writerow(row)
        return buf.getvalue()
