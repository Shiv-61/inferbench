"""Multi-metric benchmark comparison showing trade-offs across runs."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from inferbench.results.models import BenchmarkResult


class MetricDelta(BaseModel):
    """Comparison delta between a baseline (A) and candidate (B) run."""

    metric: str
    unit: str
    baseline_value: float | None
    candidate_value: float | None
    absolute_diff: float | None = None
    percent_change: float | None = None
    direction: Literal["lower_is_better", "higher_is_better"]
    better_run: Literal["baseline", "candidate", "tie", "unavailable"] = "unavailable"


class ComparisonResult(BaseModel):
    """Structured multi-metric comparison between two BenchmarkResult runs."""

    baseline_label: str
    candidate_label: str
    baseline_backend: str
    candidate_backend: str
    lower_latency_run: str | None = None
    higher_throughput_run: str | None = None
    lower_memory_run: str | None = None
    deltas: list[MetricDelta] = Field(default_factory=list)
    tradeoffs: list[str] = Field(default_factory=list)
    equivalence_warnings: list[str] = Field(default_factory=list)

    def format_text(self) -> str:
        """Render a human-readable comparison table with trade-off notes."""
        lines = [
            f"Comparison: {self.baseline_label} (baseline) vs {self.candidate_label} (candidate)",
            "-" * 78,
            f"Lower Mean Latency : {self.lower_latency_run or 'N/A'}",
            f"Higher RPS         : {self.higher_throughput_run or 'N/A'}",
            f"Lower Peak RSS     : {self.lower_memory_run or 'N/A'}",
            "",
            f"{'Metric':<28} {'Baseline':>12} {'Candidate':>12} {'Delta %':>10} {'Better':>12}",
            "-" * 78,
        ]
        for d in self.deltas:
            b_str = f"{d.baseline_value:.3f}" if d.baseline_value is not None else "N/A"
            c_str = f"{d.candidate_value:.3f}" if d.candidate_value is not None else "N/A"
            p_str = f"{d.percent_change:+.2f}%" if d.percent_change is not None else "N/A"
            lines.append(
                f"{d.metric + ' (' + d.unit + ')':<28} {b_str:>12} {c_str:>12} {p_str:>10} {d.better_run:>12}"
            )
        if self.tradeoffs:
            lines.append("")
            lines.append("Trade-offs & Observations:")
            for note in self.tradeoffs:
                lines.append(f"  - {note}")
        if self.equivalence_warnings:
            lines.append("")
            lines.append("Equivalence Warnings:")
            for warn in self.equivalence_warnings:
                lines.append(f"  ! {warn}")
        return "\n".join(lines)

    def to_json(self, indent: int = 2) -> str:
        return str(self.model_dump_json(indent=indent))

    def to_html(self) -> str:
        """Render a self-contained HTML comparison report."""
        rows = []
        for d in self.deltas:
            b_str = f"{d.baseline_value:.3f}" if d.baseline_value is not None else "N/A"
            c_str = f"{d.candidate_value:.3f}" if d.candidate_value is not None else "N/A"
            p_str = f"{d.percent_change:+.2f}%" if d.percent_change is not None else "N/A"
            rows.append(
                f"<tr><td>{html.escape(d.metric)} ({html.escape(d.unit)})</td>"
                f"<td>{b_str}</td><td>{c_str}</td><td>{p_str}</td>"
                f"<td>{html.escape(d.better_run)}</td></tr>"
            )
        tradeoff_items = "".join(f"<li>{html.escape(t)}</li>" for t in self.tradeoffs)
        warn_html = (
            "<p>Configurations match on key comparability dimensions.</p>"
            if not self.equivalence_warnings
            else "<ul>"
            + "".join(f"<li>{html.escape(w)}</li>" for w in self.equivalence_warnings)
            + "</ul>"
        )
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>InferBench Comparison</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #1f2937; background: #f8fafc; }}
  section {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.25rem; margin-bottom: 1.25rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 0.5rem 0.6rem; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <h1>InferBench Comparison Report</h1>
  <p><strong>Baseline:</strong> {html.escape(self.baseline_label)} vs <strong>Candidate:</strong> {html.escape(self.candidate_label)}</p>
  <section>
    <h2>Metric Deltas</h2>
    <table>
      <thead><tr><th>Metric</th><th>Baseline</th><th>Candidate</th><th>Delta %</th><th>Better</th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </section>
  <section><h2>Trade-offs &amp; Observations</h2><ul>{tradeoff_items}</ul></section>
  <section><h2>Equivalence Checks</h2>{warn_html}</section>
</body>
</html>
"""

    def save(self, output_path: str | Path, *, format: str = "json") -> Path:
        """Save comparison report as json, html, or text."""
        fmt = format.strip().lower()
        if fmt == "json":
            content = self.to_json(indent=2)
        elif fmt == "html":
            content = self.to_html()
        elif fmt == "text":
            content = self.format_text()
        else:
            raise ValueError(
                f"Unsupported comparison format '{format}'. Use 'text', 'json', or 'html'."
            )
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target


def _compute_delta(
    metric: str,
    unit: str,
    a: float | None,
    b: float | None,
    direction: Literal["lower_is_better", "higher_is_better"],
) -> MetricDelta:
    if a is None or b is None:
        return MetricDelta(
            metric=metric,
            unit=unit,
            baseline_value=a,
            candidate_value=b,
            direction=direction,
            better_run="unavailable",
        )

    diff = b - a
    pct = ((b - a) / a) * 100.0 if a != 0.0 else None
    if abs(diff) <= 1e-9:
        better: Literal["baseline", "candidate", "tie", "unavailable"] = "tie"
    elif direction == "lower_is_better":
        better = "candidate" if b < a else "baseline"
    else:
        better = "candidate" if b > a else "baseline"

    return MetricDelta(
        metric=metric,
        unit=unit,
        baseline_value=a,
        candidate_value=b,
        absolute_diff=diff,
        percent_change=pct,
        direction=direction,
        better_run=better,
    )


def _label_for(result: BenchmarkResult, fallback: str) -> str:
    model = result.model or "model"
    return f"{result.backend}:{model} ({result.run_id or fallback})"


def compare_results(
    baseline: BenchmarkResult,
    candidate: BenchmarkResult,
    *,
    baseline_label: str | None = None,
    candidate_label: str | None = None,
) -> ComparisonResult:
    """Compare two BenchmarkResult instances across latency, throughput, tokens, and memory."""
    b_label = baseline_label or _label_for(baseline, "baseline")
    c_label = candidate_label or _label_for(candidate, "candidate")

    deltas = [
        _compute_delta(
            "Mean Latency",
            "ms",
            baseline.latency.mean_ms,
            candidate.latency.mean_ms,
            "lower_is_better",
        ),
        _compute_delta(
            "P50 Latency",
            "ms",
            baseline.latency.p50_ms,
            candidate.latency.p50_ms,
            "lower_is_better",
        ),
        _compute_delta(
            "P95 Latency",
            "ms",
            baseline.latency.p95_ms,
            candidate.latency.p95_ms,
            "lower_is_better",
        ),
        _compute_delta(
            "P99 Latency",
            "ms",
            baseline.latency.p99_ms,
            candidate.latency.p99_ms,
            "lower_is_better",
        ),
        _compute_delta(
            "Throughput",
            "req/s",
            baseline.throughput.requests_per_second,
            candidate.throughput.requests_per_second,
            "higher_is_better",
        ),
        _compute_delta(
            "Output Throughput",
            "tok/s",
            baseline.throughput.output_tokens_per_second,
            candidate.throughput.output_tokens_per_second,
            "higher_is_better",
        ),
        _compute_delta(
            "Peak Process RSS",
            "MB",
            baseline.memory.peak_process_rss_mb,
            candidate.memory.peak_process_rss_mb,
            "lower_is_better",
        ),
        _compute_delta(
            "CUDA Peak Allocated",
            "MB",
            baseline.memory.cuda_peak_allocated_mb
            if (baseline.memory.cuda_available or candidate.memory.cuda_available)
            else None,
            candidate.memory.cuda_peak_allocated_mb
            if (baseline.memory.cuda_available or candidate.memory.cuda_available)
            else None,
            "lower_is_better",
        ),
    ]

    def _winner(metric_name: str) -> str | None:
        for d in deltas:
            if d.metric == metric_name:
                if d.better_run == "baseline":
                    return b_label
                if d.better_run == "candidate":
                    return c_label
                if d.better_run == "tie":
                    return "tie"
        return None

    lower_latency = _winner("Mean Latency")
    higher_throughput = _winner("Throughput")
    lower_memory = _winner("Peak Process RSS")

    tradeoffs: list[str] = []
    if (
        lower_latency
        and higher_throughput
        and lower_latency != higher_throughput
        and "tie"
        not in {
            lower_latency,
            higher_throughput,
        }
    ):
        tradeoffs.append(
            f"{lower_latency} achieves lower mean latency, whereas {higher_throughput} "
            f"achieves higher request throughput."
        )
    if (
        lower_latency
        and lower_memory
        and lower_latency != lower_memory
        and "tie"
        not in {
            lower_latency,
            lower_memory,
        }
    ):
        tradeoffs.append(
            f"{lower_latency} is faster on mean latency, while {lower_memory} uses less peak RSS memory."
        )
    if baseline.throughput.failed_requests or candidate.throughput.failed_requests:
        tradeoffs.append(
            f"Failed requests: baseline={baseline.throughput.failed_requests}, "
            f"candidate={candidate.throughput.failed_requests}."
        )
    if baseline.concurrency != candidate.concurrency:
        tradeoffs.append(
            f"Concurrency differs (baseline={baseline.concurrency}, candidate={candidate.concurrency}); "
            "compare throughput alongside tail latency."
        )
    if not tradeoffs:
        tradeoffs.append(
            "Evaluate latency percentiles (P50/P95/P99), throughput, and memory footprint together."
        )

    equivalence_warnings: list[str] = []
    if baseline.model != candidate.model:
        equivalence_warnings.append(
            f"Model differs (baseline={baseline.model}, candidate={candidate.model}); not an apples-to-apples weights comparison."
        )
    if baseline.device != candidate.device:
        equivalence_warnings.append(
            f"Device differs (baseline={baseline.device}, candidate={candidate.device}); hardware conditions are not equivalent."
        )
    if baseline.precision != candidate.precision:
        equivalence_warnings.append(
            f"Precision differs (baseline={baseline.precision}, candidate={candidate.precision})."
        )
    if baseline.config.get("max_tokens") != candidate.config.get("max_tokens"):
        equivalence_warnings.append(
            f"max_tokens differs (baseline={baseline.config.get('max_tokens')}, candidate={candidate.config.get('max_tokens')})."
        )
    if baseline.config.get("temperature") != candidate.config.get("temperature"):
        equivalence_warnings.append(
            f"temperature differs (baseline={baseline.config.get('temperature')}, candidate={candidate.config.get('temperature')})."
        )

    return ComparisonResult(
        baseline_label=b_label,
        candidate_label=c_label,
        baseline_backend=baseline.backend,
        candidate_backend=candidate.backend,
        lower_latency_run=lower_latency,
        higher_throughput_run=higher_throughput,
        lower_memory_run=lower_memory,
        deltas=deltas,
        tradeoffs=tradeoffs,
        equivalence_warnings=equivalence_warnings,
    )
