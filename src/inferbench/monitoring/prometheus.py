"""Optional Prometheus metrics exporter with bounded labels and explicit opt-in."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from inferbench.core.exceptions import DependencyError
from inferbench.results.models import BenchmarkResult, RequestResult


class PrometheusExporter:
    """Exposes InferBench metrics via prometheus_client without starting a server automatically.

    Uses bounded labels (``backend``, ``model``, ``status``, ``error_type``) and never
    includes unbounded labels such as ``request_id`` or prompt text.
    """

    def __init__(self, *, registry: Any | None = None) -> None:
        try:
            import prometheus_client
        except ImportError as exc:
            raise DependencyError(
                "prometheus-client",
                extra="prometheus",
                feature="Prometheus metrics exporter",
            ) from exc

        self._prom = prometheus_client
        self.registry = registry if registry is not None else prometheus_client.CollectorRegistry()

        self.requests_total = prometheus_client.Counter(
            "inferbench_requests_total",
            "Total inference requests processed by InferBench",
            ["backend", "model", "status"],
            registry=self.registry,
        )
        self.request_duration_seconds = prometheus_client.Histogram(
            "inferbench_request_duration_seconds",
            "End-to-end inference request duration in seconds",
            ["backend", "model"],
            registry=self.registry,
        )
        self.input_tokens_total = prometheus_client.Counter(
            "inferbench_input_tokens_total",
            "Total input tokens processed",
            ["backend", "model"],
            registry=self.registry,
        )
        self.output_tokens_total = prometheus_client.Counter(
            "inferbench_output_tokens_total",
            "Total output tokens generated",
            ["backend", "model"],
            registry=self.registry,
        )
        self.time_to_first_token_seconds = prometheus_client.Histogram(
            "inferbench_time_to_first_token_seconds",
            "Time to first token in seconds",
            ["backend", "model"],
            registry=self.registry,
        )
        self.active_requests = prometheus_client.Gauge(
            "inferbench_active_requests",
            "Number of currently active inference requests",
            ["backend", "model"],
            registry=self.registry,
        )
        self.errors_total = prometheus_client.Counter(
            "inferbench_errors_total",
            "Total inference errors by bounded error type",
            ["backend", "model", "error_type"],
            registry=self.registry,
        )

    @staticmethod
    def _sanitize_label(value: str | None, default: str = "unknown") -> str:
        if not value:
            return default
        return value[:128]

    @contextmanager
    def track_active(self, backend: str, model: str | None) -> Generator[None, None, None]:
        """Track in-flight active requests safely."""
        b = self._sanitize_label(backend)
        m = self._sanitize_label(model)
        gauge = self.active_requests.labels(backend=b, model=m)
        gauge.inc()
        try:
            yield
        finally:
            gauge.dec()

    def record_request(self, backend: str, model: str | None, result: RequestResult) -> None:
        """Record metrics for a single RequestResult."""
        b = self._sanitize_label(backend)
        m = self._sanitize_label(model)
        status = "success" if result.success else "error"

        self.requests_total.labels(backend=b, model=m, status=status).inc()
        self.request_duration_seconds.labels(backend=b, model=m).observe(
            result.e2e_latency_ms / 1000.0
        )

        if result.input_tokens is not None and result.input_tokens > 0:
            self.input_tokens_total.labels(backend=b, model=m).inc(result.input_tokens)
        if result.output_tokens is not None and result.output_tokens > 0:
            self.output_tokens_total.labels(backend=b, model=m).inc(result.output_tokens)
        if result.ttft_ms is not None:
            self.time_to_first_token_seconds.labels(backend=b, model=m).observe(
                result.ttft_ms / 1000.0
            )
        if not result.success:
            err_type = "unknown"
            if result.error and ":" in result.error:
                err_type = result.error.split(":", 1)[0].strip()
            self.errors_total.labels(
                backend=b, model=m, error_type=self._sanitize_label(err_type)
            ).inc()

    def record_benchmark_result(self, benchmark_result: BenchmarkResult) -> None:
        """Record all per-request metrics contained in a BenchmarkResult."""
        for req in benchmark_result.requests:
            self.record_request(benchmark_result.backend, benchmark_result.model, req)

    def generate_latest(self) -> bytes:
        """Render metrics in Prometheus text exposition format."""
        data: bytes = self._prom.generate_latest(self.registry)
        return data

    def start_http_server(self, port: int = 9090, addr: str = "127.0.0.1") -> Any:
        """Explicitly start a Prometheus HTTP endpoint when requested by the caller."""
        return self._prom.start_http_server(port=port, addr=addr, registry=self.registry)
