"""Unit tests for inferbench.results collector, storage, and comparison."""

from __future__ import annotations

from pathlib import Path

import pytest

from inferbench.core.config import BenchmarkConfig
from inferbench.core.exceptions import ReportingError
from inferbench.results.collector import ResultCollector
from inferbench.results.comparison import compare_results
from inferbench.results.models import BackendMetadata, BenchmarkResult, ProfileResult, RequestResult
from inferbench.results.storage import (
    load_benchmark_result,
    load_profile_result,
    save_benchmark_result,
    save_profile_result,
)


def test_result_collector_and_storage_roundtrip(tmp_path: Path) -> None:
    cfg = BenchmarkConfig(
        backend="pytorch",
        model="tiny-mlp",
        warmup_iterations=2,
        measurement_iterations=3,
        api_key="sk-secret-do-not-save",  # type: ignore[arg-type]
    )
    collector = ResultCollector(cfg, run_id="run-001")
    collector.add_request(
        RequestResult(request_id="r1", success=True, e2e_latency_ms=10.0, output_tokens=8)
    )
    collector.add_request(
        RequestResult(request_id="r2", success=False, error="bad input", e2e_latency_ms=2.0)
    )

    result = collector.build(
        wall_time_seconds=0.5,
        backend_metadata=BackendMetadata(backend="pytorch", model="tiny-mlp", device="cpu"),
        resolved_device="cpu",
    )
    assert result.run_id == "run-001"
    assert result.throughput.completed_requests == 1
    assert result.throughput.failed_requests == 1
    assert len(result.errors) == 1
    assert "sk-secret-do-not-save" not in result.to_json()

    out_file = tmp_path / "result.json"
    save_benchmark_result(result, out_file)
    loaded = load_benchmark_result(out_file)
    assert loaded.run_id == "run-001"
    assert loaded.latency.mean_ms == pytest.approx(10.0)


def test_load_missing_and_corrupt_results_raise(tmp_path: Path) -> None:
    with pytest.raises(ReportingError):
        load_benchmark_result(tmp_path / "does_not_exist.json")
    with pytest.raises(ReportingError):
        load_profile_result(tmp_path / "missing_profile.json")

    bad = tmp_path / "corrupt.json"
    bad.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ReportingError):
        load_benchmark_result(bad)
    with pytest.raises(ReportingError):
        load_profile_result(bad)


def test_profile_result_storage_roundtrip(tmp_path: Path) -> None:
    prof = ProfileResult(duration_ms=12.3, activities=["cpu"], bottlenecks=["op1"])
    out = tmp_path / "prof.json"
    save_profile_result(prof, out)
    loaded = load_profile_result(out)
    assert loaded.duration_ms == pytest.approx(12.3)
    assert loaded.activities == ["cpu"]


def test_compare_results_highlights_tradeoffs() -> None:
    run_a = BenchmarkResult(
        run_id="a",
        backend="pytorch",
        model="m",
        concurrency=1,
    )
    run_a.latency.mean_ms = 10.0
    run_a.latency.p50_ms = 10.0
    run_a.latency.p95_ms = 12.0
    run_a.latency.p99_ms = 15.0
    run_a.throughput.requests_per_second = 50.0
    run_a.memory.peak_process_rss_mb = 200.0

    run_b = BenchmarkResult(
        run_id="b",
        backend="vllm",
        model="m",
        concurrency=8,
    )
    run_b.latency.mean_ms = 25.0
    run_b.latency.p50_ms = 24.0
    run_b.latency.p95_ms = 30.0
    run_b.latency.p99_ms = 35.0
    run_b.throughput.requests_per_second = 200.0
    run_b.memory.peak_process_rss_mb = 800.0

    comp = run_a.compare(run_b)
    assert comp.lower_latency_run is not None and "pytorch" in comp.lower_latency_run
    assert comp.higher_throughput_run is not None and "vllm" in comp.higher_throughput_run
    assert comp.lower_memory_run is not None and "pytorch" in comp.lower_memory_run
    text = comp.format_text()
    assert "Trade-offs" in text
    assert "+300.00%" in text
    # Verify compare_results can also be called directly
    comp2 = compare_results(run_a, run_b, baseline_label="A", candidate_label="B")
    assert comp2.baseline_label == "A"

    run_c = BenchmarkResult(run_id="c", backend="transformers", model="m", concurrency=2)
    run_c.latency.mean_ms = 18.0
    multi = run_a.compare(run_b, run_c)
    assert len(multi.results) == 3
    assert "transformers:m" in multi.format_summary()
