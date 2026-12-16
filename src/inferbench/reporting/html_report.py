"""Self-contained HTML report formatter for InferBench."""

from __future__ import annotations

import html
import json

from inferbench.core.exceptions import ReportingError
from inferbench.core.interfaces import BaseReporter
from inferbench.core.registry import REPORTER_REGISTRY
from inferbench.results.models import BenchmarkResult, LatencySummary


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _fmt_num(val: float | None, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:.3f}{suffix}"


def _latency_row(label: str, summary: LatencySummary | None) -> str:
    if summary is None or summary.count == 0:
        return f"<tr><td>{_esc(label)}</td><td>0</td><td colspan='8'>N/A</td></tr>"
    return (
        f"<tr>"
        f"<td>{_esc(label)}</td>"
        f"<td>{summary.count}</td>"
        f"<td>{summary.mean_ms:.3f}</td>"
        f"<td>{summary.median_ms:.3f}</td>"
        f"<td>{summary.min_ms:.3f}</td>"
        f"<td>{summary.max_ms:.3f}</td>"
        f"<td>{summary.std_ms:.3f}</td>"
        f"<td>{summary.p50_ms:.3f}</td>"
        f"<td>{summary.p95_ms:.3f}</td>"
        f"<td>{summary.p99_ms:.3f}</td>"
        f"</tr>"
    )


@REPORTER_REGISTRY.register("html")
class HTMLReporter(BaseReporter):
    """Generates a self-contained HTML benchmark report."""

    format_name = "html"

    def render(self, result: BenchmarkResult) -> str:
        if not isinstance(result, BenchmarkResult):
            raise ReportingError("HTMLReporter expects a BenchmarkResult instance")

        lat = result.latency
        tp = result.throughput
        tok = result.tokens
        mem = result.memory
        env = result.environment

        latency_rows = "\n".join(
            [
                _latency_row("End-to-End (E2E)", lat.e2e),
                _latency_row("Model Execution", lat.model_execution),
                _latency_row("Queue Delay", lat.queue_delay),
                _latency_row(
                    "TTFT (approx)" if lat.ttft_estimated else "TTFT",
                    lat.ttft,
                ),
                _latency_row("TPOT", lat.tpot),
                _latency_row("ITL", lat.itl),
            ]
        )

        error_section = (
            "<p>No errors recorded.</p>"
            if not result.errors
            else "<ul>" + "".join(f"<li>{_esc(err)}</li>" for err in result.errors[:50]) + "</ul>"
        )

        config_json = _esc(json.dumps(result.config, indent=2, sort_keys=True))
        env_json = _esc(json.dumps(env.model_dump(mode="json"), indent=2, sort_keys=True))

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>InferBench Report - {_esc(result.backend)} ({_esc(result.run_id)})</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #1f2937; background: #f8fafc; }}
  h1, h2 {{ color: #0f172a; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin-bottom: 1.5rem; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1rem; }}
  .card .label {{ font-size: 0.8rem; color: #64748b; text-transform: uppercase; }}
  .card .value {{ font-size: 1.35rem; font-weight: 600; margin-top: 0.25rem; color: #0f172a; }}
  section {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.25rem; margin-bottom: 1.25rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 0.5rem 0.6rem; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f1f5f9; color: #334155; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 1rem; border-radius: 6px; overflow-x: auto; font-size: 0.85rem; }}
</style>
</head>
<body>
  <h1>InferBench Report</h1>
  <p>Run ID: <code>{_esc(result.run_id)}</code> | Backend: <strong>{_esc(result.backend)}</strong> | Model: <strong>{_esc(result.model or "N/A")}</strong> | Timestamp: {_esc(result.timestamp)}</p>

  <div class="grid">
    <div class="card"><div class="label">Mean Latency</div><div class="value">{lat.mean_ms:.2f} ms</div></div>
    <div class="card"><div class="label">P95 Latency</div><div class="value">{lat.p95_ms:.2f} ms</div></div>
    <div class="card"><div class="label">Throughput</div><div class="value">{tp.requests_per_second:.2f} req/s</div></div>
    <div class="card"><div class="label">Completed / Failed</div><div class="value">{tp.completed_requests} / {tp.failed_requests}</div></div>
    <div class="card"><div class="label">Peak RSS Memory</div><div class="value">{mem.peak_process_rss_mb:.1f} MB</div></div>
    <div class="card"><div class="label">CUDA Peak Alloc</div><div class="value">{mem.cuda_peak_allocated_mb:.1f} MB</div></div>
  </div>

  <section>
    <h2>Latency Statistics (ms)</h2>
    <table>
      <thead>
        <tr><th>Series</th><th>Count</th><th>Mean</th><th>Median</th><th>Min</th><th>Max</th><th>Std</th><th>P50</th><th>P95</th><th>P99</th></tr>
      </thead>
      <tbody>
        {latency_rows}
      </tbody>
    </table>
  </section>

  <section>
    <h2>Throughput &amp; Token Metrics</h2>
    <table>
      <tbody>
        <tr><td>Wall-Clock Interval</td><td>{tp.wall_time_seconds:.4f} s</td></tr>
        <tr><td>Requests per Second</td><td>{tp.requests_per_second:.3f} req/s</td></tr>
        <tr><td>Input Tokens per Second</td><td>{_fmt_num(tp.input_tokens_per_second, " tok/s")}</td></tr>
        <tr><td>Output Tokens per Second (Aggregate)</td><td>{_fmt_num(tp.output_tokens_per_second, " tok/s")}</td></tr>
        <tr><td>Per-Request Output Speed (Mean)</td><td>{_fmt_num(tok.per_request_output_tokens_per_sec_mean, " tok/s")}</td></tr>
        <tr><td>Total Input / Output Tokens</td><td>{tok.total_input_tokens} / {tok.total_output_tokens} (estimated={_esc(tok.any_estimated)})</td></tr>
      </tbody>
    </table>
  </section>

  <section>
    <h2>Memory Metrics (MB)</h2>
    <table>
      <tbody>
        <tr><td>Process RSS (Current / Peak)</td><td>{mem.process_rss_mb:.2f} / {mem.peak_process_rss_mb:.2f} MB</td></tr>
        <tr><td>System Memory (Available / Total)</td><td>{mem.system_memory_available_mb:.2f} / {mem.system_memory_total_mb:.2f} MB</td></tr>
        <tr><td>CUDA Allocated (Current / Peak)</td><td>{mem.cuda_allocated_mb:.2f} / {mem.cuda_peak_allocated_mb:.2f} MB</td></tr>
        <tr><td>CUDA Reserved (Current / Peak)</td><td>{mem.cuda_reserved_mb:.2f} / {mem.cuda_peak_reserved_mb:.2f} MB</td></tr>
      </tbody>
    </table>
  </section>

  <section>
    <h2>Errors ({len(result.errors)})</h2>
    {error_section}
  </section>

  <section>
    <h2>Environment</h2>
    <pre>{env_json}</pre>
  </section>

  <section>
    <h2>Configuration (Redacted)</h2>
    <pre>{config_json}</pre>
  </section>
</body>
</html>
"""
