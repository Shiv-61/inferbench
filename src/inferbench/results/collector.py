"""Result collector for assembling BenchmarkResult objects from request samples."""

from __future__ import annotations

import uuid
from typing import Any

from inferbench.core.config import BenchmarkConfig
from inferbench.core.lifecycle import discover_environment, utc_now_iso
from inferbench.results.models import (
    BackendMetadata,
    BenchmarkResult,
    EnvironmentMetadata,
    GPUStats,
    MemoryMetrics,
    RequestResult,
    SystemUtilizationSample,
)


class ResultCollector:
    """Collects per-request measurements and constructs a validated BenchmarkResult."""

    def __init__(self, config: BenchmarkConfig, run_id: str | None = None) -> None:
        self.config = config
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self._requests: list[RequestResult] = []
        self._errors: list[str] = []

    def add_request(self, result: RequestResult) -> None:
        """Record a measured request result (success or failure)."""
        self._requests.append(result)
        if not result.success and result.error:
            self._errors.append(f"[{result.request_id}] {result.error}")

    def add_error(self, message: str) -> None:
        """Record a run-level error message."""
        self._errors.append(message)

    @property
    def requests(self) -> list[RequestResult]:
        return list(self._requests)

    def build(
        self,
        *,
        wall_time_seconds: float,
        backend_metadata: BackendMetadata | dict[str, Any],
        resolved_device: str,
        memory_metrics: MemoryMetrics | None = None,
        gpu_stats: list[GPUStats] | None = None,
        system_samples: list[SystemUtilizationSample] | None = None,
    ) -> BenchmarkResult:
        """Aggregate collected requests and telemetry into a BenchmarkResult."""
        from inferbench.metrics.aggregation import aggregate_benchmark_metrics
        from inferbench.metrics.memory import collect_memory_metrics

        env = EnvironmentMetadata(**discover_environment())
        meta = (
            backend_metadata
            if isinstance(backend_metadata, BackendMetadata)
            else BackendMetadata(**backend_metadata)
        )
        latency, throughput, tokens = aggregate_benchmark_metrics(
            self._requests, wall_time_seconds=wall_time_seconds
        )
        mem = memory_metrics if memory_metrics is not None else collect_memory_metrics()

        return BenchmarkResult(
            timestamp=utc_now_iso(),
            run_id=self.run_id,
            backend=self.config.backend,
            model=self.config.model or meta.model,
            device=resolved_device,
            precision=self.config.precision.value,
            batch_size=self.config.batch_size,
            concurrency=self.config.concurrency,
            warmup_iterations=self.config.warmup_iterations,
            measurement_iterations=self.config.measurement_iterations,
            config=self.config.to_safe_dict(),
            environment=env,
            backend_metadata=meta,
            latency=latency,
            throughput=throughput,
            tokens=tokens,
            memory=mem,
            gpu_stats=gpu_stats or [],
            system_samples=system_samples or [],
            requests=list(self._requests),
            errors=list(self._errors),
        )
