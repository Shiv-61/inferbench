"""Reporting manager and human-readable text reporter."""

from __future__ import annotations

from pathlib import Path

from inferbench.core.exceptions import ReportingError
from inferbench.core.interfaces import BaseReporter
from inferbench.core.registry import REPORTER_REGISTRY
from inferbench.results.models import BenchmarkResult


@REPORTER_REGISTRY.register("text")
class TextReporter(BaseReporter):
    """Formats BenchmarkResult into a concise terminal-friendly summary."""

    format_name = "text"

    def render(self, result: BenchmarkResult) -> str:
        if not isinstance(result, BenchmarkResult):
            raise ReportingError("TextReporter expects a BenchmarkResult instance")

        lat = result.latency
        tp = result.throughput
        tok = result.tokens
        mem = result.memory

        lines = [
            f"InferBench Report | run_id={result.run_id} | backend={result.backend} | model={result.model or 'N/A'}",
            f"Device={result.device} | Precision={result.precision} | Batch={result.batch_size} | Concurrency={result.concurrency}",
            "-" * 76,
            (
                f"Requests  : completed={tp.completed_requests}, failed={tp.failed_requests}, "
                f"wall_time={tp.wall_time_seconds:.4f}s, rps={tp.requests_per_second:.2f}"
            ),
            (
                f"Latency   : mean={lat.mean_ms:.3f}ms, p50={lat.p50_ms:.3f}ms, "
                f"p95={lat.p95_ms:.3f}ms, p99={lat.p99_ms:.3f}ms "
                f"(min={lat.min_ms:.3f}ms, max={lat.max_ms:.3f}ms)"
            ),
        ]
        if lat.ttft is not None:
            tag = " (approx)" if lat.ttft_estimated else ""
            lines.append(
                f"TTFT{tag:<6}: mean={lat.ttft.mean_ms:.3f}ms, p95={lat.ttft.p95_ms:.3f}ms"
            )
        if lat.tpot is not None:
            lines.append(f"TPOT      : mean={lat.tpot.mean_ms:.3f}ms, p95={lat.tpot.p95_ms:.3f}ms")
        if tok.total_tokens > 0:
            out_tps = (
                f"{tp.output_tokens_per_second:.2f}"
                if tp.output_tokens_per_second is not None
                else "N/A"
            )
            est_note = " (includes estimates)" if tok.any_estimated else ""
            lines.append(
                f"Tokens    : in={tok.total_input_tokens}, out={tok.total_output_tokens}, "
                f"out_tok/s={out_tps}{est_note}"
            )
        lines.append(
            f"Memory    : rss={mem.process_rss_mb:.2f}MB, peak_rss={mem.peak_process_rss_mb:.2f}MB"
            + (
                f", cuda_alloc={mem.cuda_allocated_mb:.2f}MB, cuda_reserved={mem.cuda_reserved_mb:.2f}MB"
                if mem.cuda_available
                else ""
            )
        )
        if result.errors:
            lines.append(f"Errors    : {len(result.errors)} error(s); first={result.errors[0]}")
        return "\n".join(lines)


class ReportManager:
    """Dispatches rendering and writing of BenchmarkResult reports."""

    def __init__(self) -> None:
        # Ensure built-in reporters are registered.
        import inferbench.reporting.csv_report
        import inferbench.reporting.html_report
        import inferbench.reporting.json_report  # noqa: F401

    def get_reporter(self, format: str = "text") -> BaseReporter:
        fmt = format.strip().lower()
        if fmt not in REPORTER_REGISTRY:
            available = ", ".join(REPORTER_REGISTRY.list())
            raise ReportingError(f"Unsupported report format '{format}'. Available: {available}")
        return REPORTER_REGISTRY.create(fmt)  # type: ignore[return-value]

    def render(self, result: BenchmarkResult, *, format: str = "text") -> str:
        reporter = self.get_reporter(format)
        return reporter.render(result)

    def write(
        self,
        result: BenchmarkResult,
        output_path: str | Path,
        *,
        format: str | None = None,
    ) -> Path:
        path = Path(output_path)
        resolved_format = format
        if resolved_format is None:
            ext = path.suffix.lower().lstrip(".")
            resolved_format = ext if ext in REPORTER_REGISTRY else "json"
        reporter = self.get_reporter(resolved_format)
        return reporter.write(result, path)
