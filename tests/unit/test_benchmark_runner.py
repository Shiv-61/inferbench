"""Unit tests for InferBench runner, concurrency, warmup, and comparison."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pydantic import ValidationError as PydanticValidationError

from inferbench.benchmarking.benchmark import Benchmark
from inferbench.benchmarking.comparison import BenchmarkComparison
from inferbench.benchmarking.concurrency import run_concurrent_async
from inferbench.core.config import BackendConfig, BenchmarkConfig
from inferbench.core.exceptions import ConfigurationError
from inferbench.core.interfaces import BaseBackend, InferenceRequest, InferenceResponse


class _CountingFakeBackend(BaseBackend):
    name = "fake"
    supports_async = True
    supports_streaming = False

    def __init__(self, *, delay_s: float = 0.01, fail_on_call: int | None = None) -> None:
        self.delay_s = delay_s
        self.fail_on_call = fail_on_call
        self.loaded = False
        self.unloaded = False
        self.warmup_calls = 0
        self.generate_calls = 0

    def load(self) -> None:
        self.loaded = True

    def warmup(self, sample_requests=None) -> None:
        self.warmup_calls += len(sample_requests or [])

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        self.generate_calls += 1
        if self.fail_on_call == self.generate_calls:
            raise RuntimeError("simulated backend error")
        return InferenceResponse(
            request_id=request.request_id,
            text="ok",
            input_tokens=4,
            output_tokens=8,
            model_latency_ms=1.5,
            finish_reason="stop",
        )

    async def generate_async(self, request: InferenceRequest) -> InferenceResponse:
        self.generate_calls += 1
        call_idx = self.generate_calls
        await asyncio.sleep(self.delay_s)
        if self.fail_on_call == call_idx:
            raise RuntimeError("simulated async failure")
        return InferenceResponse(
            request_id=request.request_id,
            text="ok-async",
            input_tokens=5,
            output_tokens=10,
            ttft_ms=self.delay_s * 500.0,
            model_latency_ms=self.delay_s * 1000.0,
            finish_reason="stop",
        )

    def unload(self) -> None:
        self.unloaded = True

    def get_metadata(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model": "fake-llm",
            "device": "cpu",
            "supports_async": True,
        }


def test_benchmark_warmup_isolated_and_lifecycle_cleaned_up() -> None:
    backend = _CountingFakeBackend(delay_s=0.005)
    bm = Benchmark(
        backend=backend,
        warmup_iterations=4,
        measurement_iterations=6,
        concurrency=1,
        execution_mode="sync",
        collect_system_metrics=False,
    )
    res = bm.run(prompts=["hello"])
    assert backend.loaded is True
    assert backend.unloaded is True
    assert backend.warmup_calls == 4
    assert backend.generate_calls == 6
    assert res.throughput.completed_requests == 6
    assert res.throughput.failed_requests == 0
    assert res.tokens.total_input_tokens == 24
    assert res.tokens.total_output_tokens == 48


def test_benchmark_concurrent_failure_isolation_and_queue_delay() -> None:
    backend = _CountingFakeBackend(delay_s=0.015, fail_on_call=3)
    bm = Benchmark(
        backend=backend,
        warmup_iterations=0,
        measurement_iterations=8,
        concurrency=3,
        collect_system_metrics=False,
    )
    res = bm.run(prompts=["p1", "p2"])
    assert backend.unloaded is True
    assert res.throughput.total_requests == 8
    assert res.throughput.completed_requests == 7
    assert res.throughput.failed_requests == 1
    assert len(res.errors) == 1
    assert "simulated async failure" in res.errors[0]
    assert res.latency.e2e.count == 7
    assert res.latency.ttft is not None
    assert res.latency.tpot is not None


async def test_async_timeout_recorded_as_failure() -> None:
    backend = _CountingFakeBackend(delay_s=0.2)
    reqs = [InferenceRequest(prompt="slow") for _ in range(3)]
    results, _ = await run_concurrent_async(
        backend,
        reqs,
        concurrency=2,
        timeout_seconds=0.03,
    )
    assert len(results) == 3
    assert all(not r.success for r in results)
    assert all(r.error and "BenchmarkTimeoutError" in r.error for r in results)


def test_benchmark_comparison_multiple_runs() -> None:
    b1 = _CountingFakeBackend(delay_s=0.005)
    b2 = _CountingFakeBackend(delay_s=0.02)

    r1 = Benchmark(
        backend=b1, warmup_iterations=0, measurement_iterations=4, collect_system_metrics=False
    ).run(prompts=["a"], concurrency=2)
    r2 = Benchmark(
        backend=b2, warmup_iterations=0, measurement_iterations=4, collect_system_metrics=False
    ).run(prompts=["a"], concurrency=1)

    comp = BenchmarkComparison([r1, r2])
    pairwise = comp.compare_pairwise()
    assert len(pairwise) == 1
    summary = comp.format_summary()
    assert "fake:fake-llm" in summary
    # Ensure BackendConfig helper works with custom config
    assert BackendConfig(backend="pytorch").backend == "pytorch"


def test_benchmark_run_validates_runtime_overrides_and_positional_prompts() -> None:
    backend = _CountingFakeBackend(delay_s=0.001)
    bm = Benchmark(
        backend=backend,
        warmup_iterations=0,
        measurement_iterations=2,
        collect_system_metrics=False,
    )
    res = bm.run(["positional prompt"])
    assert res.throughput.completed_requests == 2

    with pytest.raises(PydanticValidationError):
        bm.run(["x"], concurrency=0)
    with pytest.raises(PydanticValidationError):
        bm.run(["x"], max_tokens=0)
    with pytest.raises(PydanticValidationError):
        bm.run(["x"], temperature=5.0)


async def test_benchmark_from_config_and_run_async() -> None:
    backend = _CountingFakeBackend(delay_s=0.002)
    cfg = BenchmarkConfig(
        backend="fake",
        warmup_iterations=1,
        measurement_iterations=4,
        concurrency=2,
        collect_system_metrics=False,
    )
    bm = Benchmark.from_config(cfg, backend=backend)
    res = await bm.run_async(["async-p1"])
    assert res.throughput.completed_requests == 4
    assert backend.unloaded is True


def test_sequential_failure_isolation_and_unknown_backend() -> None:
    backend = _CountingFakeBackend(fail_on_call=2)
    bm = Benchmark(
        backend=backend,
        warmup_iterations=0,
        measurement_iterations=3,
        execution_mode="sync",
        collect_system_metrics=False,
    )
    res = bm.run(["a"])
    assert res.throughput.completed_requests == 2
    assert res.throughput.failed_requests == 1
    assert len(res.errors) == 1
    assert backend.unloaded is True

    with pytest.raises(ConfigurationError, match="Unsupported backend"):
        Benchmark(backend="does_not_exist").run(["a"])


async def test_async_cancellation_cleans_up_workers() -> None:
    backend = _CountingFakeBackend(delay_s=1.0)
    reqs = [InferenceRequest(prompt="slow") for _ in range(4)]
    task = asyncio.create_task(
        run_concurrent_async(backend, reqs, concurrency=2, timeout_seconds=5.0)
    )
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
