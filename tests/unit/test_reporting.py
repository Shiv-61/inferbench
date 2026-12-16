"""Unit tests for JSON, CSV, HTML, and Text reporting."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from inferbench.core.exceptions import ReportingError
from inferbench.reporting.reporter import ReportManager
from inferbench.results.models import BenchmarkResult, LatencySummary


def _sample_result() -> BenchmarkResult:
    res = BenchmarkResult(
        run_id="rep-123",
        backend="pytorch",
        model="<script>alert(1)</script>",
        device="cpu",
        precision="fp32",
        batch_size=2,
        concurrency=1,
        warmup_iterations=2,
        measurement_iterations=5,
        config={"backend": "pytorch", "api_key": "***REDACTED***"},
        errors=["[r1] minor warning <tag>"],
    )
    res.latency.mean_ms = 12.5
    res.latency.p50_ms = 12.0
    res.latency.p95_ms = 15.0
    res.latency.p99_ms = 16.0
    res.latency.e2e = LatencySummary(
        count=5,
        mean_ms=12.5,
        median_ms=12.0,
        min_ms=10.0,
        max_ms=16.0,
        std_ms=2.0,
        p50_ms=12.0,
        p90_ms=14.5,
        p95_ms=15.0,
        p99_ms=16.0,
    )
    res.throughput.completed_requests = 5
    res.throughput.wall_time_seconds = 0.1
    res.throughput.requests_per_second = 50.0
    res.memory.process_rss_mb = 128.0
    res.memory.peak_process_rss_mb = 140.0
    return res


def test_json_csv_html_text_reports(tmp_path: Path) -> None:
    res = _sample_result()

    text_out = res.report(format="text")
    assert "run_id=rep-123" in text_out
    assert "12.500ms" in text_out

    json_path = tmp_path / "out.json"
    json_out = res.report(format="json", output_path=json_path)
    parsed = json.loads(json_out)
    assert parsed["run_id"] == "rep-123"
    assert json_path.exists()

    csv_path = tmp_path / "out.csv"
    csv_out = res.report(format="csv", output_path=csv_path)
    rows = list(csv.reader(io.StringIO(csv_out)))
    assert len(rows) == 2
    assert "latency_mean_ms" in rows[0]
    assert csv_path.exists()

    html_path = tmp_path / "out.html"
    html_out = res.report(format="html", output_path=html_path)
    assert "<!DOCTYPE html>" in html_out
    assert "<script>alert(1)</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert html_path.exists()


def test_report_manager_rejects_unknown_format() -> None:
    manager = ReportManager()
    with pytest.raises(ReportingError):
        manager.render(_sample_result(), format="xml")
