"""High-level multi-run comparison helpers for InferBench."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from pathlib import Path

from inferbench.results.comparison import ComparisonResult, compare_results
from inferbench.results.models import BenchmarkResult


class BenchmarkComparison:
    """Compare two or more BenchmarkResult runs across latency, throughput, and memory."""

    def __init__(self, results: Sequence[BenchmarkResult]) -> None:
        if len(results) < 2:
            raise ValueError("BenchmarkComparison requires at least two BenchmarkResult objects")
        self.results = list(results)

    def compare_pairwise(self) -> list[ComparisonResult]:
        """Compare every candidate run against the first (baseline) run."""
        baseline = self.results[0]
        return [compare_results(baseline, candidate) for candidate in self.results[1:]]

    def format_summary(self) -> str:
        """Format a multi-run summary table across all runs."""
        lines = [
            f"{'Backend:Model':<32} {'Conc':>4} {'Mean(ms)':>10} {'P95(ms)':>10} {'RPS':>10} {'PeakRSS(MB)':>12}",
            "-" * 82,
        ]
        for r in self.results:
            label = f"{r.backend}:{r.model or 'model'}"[:32]
            lines.append(
                f"{label:<32} {r.concurrency:>4} {r.latency.mean_ms:>10.2f} "
                f"{r.latency.p95_ms:>10.2f} {r.throughput.requests_per_second:>10.2f} "
                f"{r.memory.peak_process_rss_mb:>12.2f}"
            )
        return "\n".join(lines)

    def to_json(self, indent: int = 2) -> str:
        """Serialize multi-run summary and pairwise comparisons to JSON."""
        payload = {
            "runs": [
                {
                    "run_id": r.run_id,
                    "backend": r.backend,
                    "model": r.model,
                    "device": r.device,
                    "precision": r.precision,
                    "concurrency": r.concurrency,
                    "mean_latency_ms": r.latency.mean_ms,
                    "p50_latency_ms": r.latency.p50_ms,
                    "p95_latency_ms": r.latency.p95_ms,
                    "p99_latency_ms": r.latency.p99_ms,
                    "requests_per_second": r.throughput.requests_per_second,
                    "output_tokens_per_second": r.throughput.output_tokens_per_second,
                    "peak_process_rss_mb": r.memory.peak_process_rss_mb,
                }
                for r in self.results
            ],
            "pairwise": [c.model_dump(mode="json") for c in self.compare_pairwise()],
        }
        return json.dumps(payload, indent=indent)

    def to_html(self) -> str:
        """Render a self-contained HTML comparison report across all runs."""
        rows = []
        for r in self.results:
            out_tps = (
                f"{r.throughput.output_tokens_per_second:.2f}"
                if r.throughput.output_tokens_per_second is not None
                else "N/A"
            )
            rows.append(
                f"<tr>"
                f"<td>{html.escape(r.backend)}</td>"
                f"<td>{html.escape(r.model or 'N/A')}</td>"
                f"<td>{r.concurrency}</td>"
                f"<td>{r.latency.mean_ms:.2f}</td>"
                f"<td>{r.latency.p50_ms:.2f}</td>"
                f"<td>{r.latency.p95_ms:.2f}</td>"
                f"<td>{r.latency.p99_ms:.2f}</td>"
                f"<td>{r.throughput.requests_per_second:.2f}</td>"
                f"<td>{out_tps}</td>"
                f"<td>{r.memory.peak_process_rss_mb:.2f}</td>"
                f"</tr>"
            )
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>InferBench Multi-Run Comparison</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #1f2937; background: #f8fafc; }}
  section {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.25rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 0.5rem 0.6rem; text-align: right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <h1>InferBench Multi-Run Comparison</h1>
  <section>
    <table>
      <thead>
        <tr>
          <th>Backend</th><th>Model</th><th>Conc</th><th>Mean (ms)</th>
          <th>P50 (ms)</th><th>P95 (ms)</th><th>P99 (ms)</th>
          <th>RPS</th><th>Out tok/s</th><th>Peak RSS (MB)</th>
        </tr>
      </thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </section>
</body>
</html>
"""

    def save(self, output_path: str | Path, *, format: str = "json") -> Path:
        fmt = format.strip().lower()
        if fmt == "json":
            content = self.to_json()
        elif fmt == "html":
            content = self.to_html()
        elif fmt == "text":
            content = self.format_summary()
        else:
            raise ValueError(f"Unsupported comparison format '{format}'.")
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target
