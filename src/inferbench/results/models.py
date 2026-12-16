"""Typed Pydantic data models for benchmark and profiling results."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field

from inferbench.core.config import BenchmarkConfig
from inferbench.core.lifecycle import utc_now_iso
from inferbench.version import __version__

__all__ = [
    "BackendMetadata",
    "BenchmarkConfig",
    "BenchmarkResult",
    "EnvironmentMetadata",
    "GPUStats",
    "LatencyMetrics",
    "LayerStats",
    "MemoryMetrics",
    "OperatorStats",
    "ProfileResult",
    "RequestResult",
    "ThroughputMetrics",
    "TokenMetrics",
]


class EnvironmentMetadata(BaseModel):
    """Host, runtime, and hardware metadata recorded for reproducibility."""

    model_config = ConfigDict(extra="allow")

    library_version: str = __version__
    python_version: str = ""
    python_implementation: str = ""
    os: str = ""
    platform: str = ""
    cpu_info: str = ""
    cpu_count_logical: int = 1
    torch_version: str | None = None
    cuda_available: bool = False
    cuda_version: str | None = None
    gpu_model: str | None = None
    gpu_count: int = 0


class BackendMetadata(BaseModel):
    """Metadata describing the inference backend and loaded model."""

    model_config = ConfigDict(extra="allow")

    backend: str
    model: str | None = None
    device: str = "cpu"
    precision: str = "auto"
    batch_size: int = 1
    supports_async: bool = False
    supports_streaming: bool = False
    model_type: str | None = None
    parameter_count: int | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class RequestResult(BaseModel):
    """Recorded metrics for a single measured inference request."""

    request_id: str
    success: bool = True
    error: str | None = None
    e2e_latency_ms: float = Field(ge=0.0)
    model_latency_ms: float | None = Field(default=None, ge=0.0)
    queue_delay_ms: float = Field(default=0.0, ge=0.0)
    ttft_ms: float | None = Field(default=None, ge=0.0)
    ttft_estimated: bool = False
    tpot_ms: float | None = Field(default=None, ge=0.0)
    itl_ms: list[float] = Field(default_factory=list)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    tokens_estimated: bool = False
    token_source: str = "unavailable"
    finish_reason: str | None = None
    started_at_perf: float | None = None
    finished_at_perf: float | None = None


class LatencySummary(BaseModel):
    """Statistical summary (in milliseconds) for a latency series."""

    count: int = 0
    mean_ms: float = 0.0
    median_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    std_ms: float = 0.0
    p50_ms: float = 0.0
    p90_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0


class LatencyMetrics(BaseModel):
    """Latency metrics distinguishing E2E, model execution, queue delay, TTFT, TPOT, and ITL."""

    mean_ms: float = 0.0
    median_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0
    std_ms: float = 0.0
    p50_ms: float = 0.0
    p90_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    e2e: LatencySummary = Field(default_factory=LatencySummary)
    model_execution: LatencySummary | None = None
    queue_delay: LatencySummary | None = None
    ttft: LatencySummary | None = None
    ttft_estimated: bool = False
    tpot: LatencySummary | None = None
    itl: LatencySummary | None = None


class ThroughputMetrics(BaseModel):
    """Throughput metrics computed over the actual benchmark wall-clock interval."""

    wall_time_seconds: float = Field(default=0.0, ge=0.0)
    total_requests: int = Field(default=0, ge=0)
    completed_requests: int = Field(default=0, ge=0)
    failed_requests: int = Field(default=0, ge=0)
    requests_per_second: float = Field(default=0.0, ge=0.0)
    input_tokens_per_second: float | None = Field(default=None, ge=0.0)
    output_tokens_per_second: float | None = Field(default=None, ge=0.0)
    total_tokens_per_second: float | None = Field(default=None, ge=0.0)


class TokenMetrics(BaseModel):
    """Token accounting metrics with explicit vs estimated provenance."""

    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    requests_with_input_tokens: int = Field(default=0, ge=0)
    requests_with_output_tokens: int = Field(default=0, ge=0)
    mean_input_tokens_per_request: float | None = None
    mean_output_tokens_per_request: float | None = None
    per_request_output_tokens_per_sec_mean: float | None = None
    aggregate_output_tokens_per_sec: float | None = None
    any_estimated: bool = False
    token_sources: list[str] = Field(default_factory=list)
    accounting_notes: str = (
        "Counts reflect exact tokenizer/model counts ('measured') or provider usage "
        "('provider_reported') unless any_estimated=True."
    )


class MemoryMetrics(BaseModel):
    """Process CPU memory and PyTorch CUDA memory metrics (in megabytes)."""

    process_rss_mb: float = 0.0
    peak_process_rss_mb: float = 0.0
    system_memory_total_mb: float = 0.0
    system_memory_available_mb: float = 0.0
    cuda_available: bool = False
    cuda_allocated_mb: float = 0.0
    cuda_reserved_mb: float = 0.0
    cuda_peak_allocated_mb: float = 0.0
    cuda_peak_reserved_mb: float = 0.0


class GPUStats(BaseModel):
    """Device-level GPU telemetry snapshot or summary."""

    device_index: int = 0
    name: str = "unknown"
    utilization_percent: float | None = None
    memory_used_mb: float | None = None
    memory_total_mb: float | None = None
    memory_utilization_percent: float | None = None
    temperature_celsius: float | None = None
    power_watts: float | None = None
    timestamp: str = Field(default_factory=utc_now_iso)
    source: str = "unavailable"
    notes: str = "Sampling-based GPU utilization is approximate and may miss sub-interval spikes."


class OperatorStats(BaseModel):
    """Structured operator-level profiling metrics from torch.profiler."""

    name: str
    call_count: int = 0
    cpu_total_us: float = 0.0
    cpu_self_us: float = 0.0
    cuda_total_us: float = 0.0
    cuda_self_us: float = 0.0
    cpu_memory_bytes: int = 0
    cuda_memory_bytes: int = 0
    self_cpu_memory_bytes: int = 0
    self_cuda_memory_bytes: int = 0
    input_shapes: list[list[int]] = Field(default_factory=list)


class LayerStats(BaseModel):
    """Module/layer-level execution metrics collected via PyTorch forward hooks."""

    module_name: str
    module_type: str
    call_count: int = 0
    total_duration_ms: float = 0.0
    mean_duration_ms: float = 0.0
    max_duration_ms: float = 0.0
    input_shapes: list[list[int]] = Field(default_factory=list)
    output_shapes: list[list[int]] = Field(default_factory=list)


class SystemUtilizationSample(BaseModel):
    """Timestamped CPU and memory utilization sample."""

    timestamp: str = Field(default_factory=utc_now_iso)
    process_cpu_percent: float = 0.0
    system_cpu_percent: float = 0.0
    process_rss_mb: float = 0.0


class ProfileResult(BaseModel):
    """Complete result produced by TorchTrace profiling."""

    timestamp: str = Field(default_factory=utc_now_iso)
    duration_ms: float = Field(default=0.0, ge=0.0)
    activities: list[str] = Field(default_factory=list)
    cuda_enabled: bool = False
    environment: EnvironmentMetadata = Field(default_factory=EnvironmentMetadata)
    memory: MemoryMetrics = Field(default_factory=MemoryMetrics)
    gpu_stats: list[GPUStats] = Field(default_factory=list)
    operators: list[OperatorStats] = Field(default_factory=list)
    layers: list[LayerStats] = Field(default_factory=list)
    system_samples: list[SystemUtilizationSample] = Field(default_factory=list)
    bottlenecks: list[str] = Field(default_factory=list)
    trace_path: str | None = None
    hook_overhead_note: str = (
        "Layer-level forward-hook timing introduces instrumentation overhead and should be "
        "compared against unprofiled runs when measuring absolute latency."
    )

    def to_json(self, indent: int = 2) -> str:
        """Serialize profiling results to JSON."""
        return str(self.model_dump_json(indent=indent))

    def save_json(self, path: str | Path) -> Path:
        """Write profiling results to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8")
        return target


class BenchmarkResult(BaseModel):
    """Complete, JSON-serializable result produced by an InferBench run."""

    timestamp: str = Field(default_factory=utc_now_iso)
    run_id: str = ""
    backend: str = ""
    model: str | None = None
    device: str = "cpu"
    precision: str = "auto"
    batch_size: int = 1
    concurrency: int = 1
    warmup_iterations: int = 0
    measurement_iterations: int = 0
    config: dict[str, Any] = Field(default_factory=dict)
    environment: EnvironmentMetadata = Field(default_factory=EnvironmentMetadata)
    backend_metadata: BackendMetadata = Field(
        default_factory=lambda: BackendMetadata(backend="unknown")
    )
    latency: LatencyMetrics = Field(default_factory=LatencyMetrics)
    throughput: ThroughputMetrics = Field(default_factory=ThroughputMetrics)
    tokens: TokenMetrics = Field(default_factory=TokenMetrics)
    memory: MemoryMetrics = Field(default_factory=MemoryMetrics)
    gpu_stats: list[GPUStats] = Field(default_factory=list)
    system_samples: list[SystemUtilizationSample] = Field(default_factory=list)
    requests: list[RequestResult] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary representation."""
        return cast(dict[str, Any], self.model_dump(mode="json"))

    def to_json(self, indent: int = 2) -> str:
        """Serialize benchmark results to JSON."""
        return str(self.model_dump_json(indent=indent))

    def report(
        self,
        format: str = "text",
        output_path: str | Path | None = None,
    ) -> str:
        """Render or save a report in text, json, csv, or html format."""
        from inferbench.reporting.reporter import ReportManager

        manager = ReportManager()
        rendered = manager.render(self, format=format)
        if output_path is not None:
            manager.write(self, output_path=output_path, format=format)
        return rendered

    def compare(self, other: BenchmarkResult, *others: BenchmarkResult) -> Any:
        """Compare this benchmark result against one or more other runs."""
        if others:
            from inferbench.benchmarking.comparison import BenchmarkComparison

            return BenchmarkComparison([self, other, *others])

        from inferbench.results.comparison import compare_results

        return compare_results(self, other)
