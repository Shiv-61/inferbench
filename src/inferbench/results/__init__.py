"""Typed result models, collectors, storage, and run comparisons."""

from inferbench.results.collector import ResultCollector
from inferbench.results.comparison import ComparisonResult, MetricDelta, compare_results
from inferbench.results.models import (
    BackendMetadata,
    BenchmarkResult,
    EnvironmentMetadata,
    GPUStats,
    LatencyMetrics,
    LatencySummary,
    LayerStats,
    MemoryMetrics,
    OperatorStats,
    ProfileResult,
    RequestResult,
    SystemUtilizationSample,
    ThroughputMetrics,
    TokenMetrics,
)
from inferbench.results.storage import (
    load_benchmark_result,
    load_profile_result,
    save_benchmark_result,
    save_profile_result,
)

__all__ = [
    "BackendMetadata",
    "BenchmarkResult",
    "ComparisonResult",
    "EnvironmentMetadata",
    "GPUStats",
    "LatencyMetrics",
    "LatencySummary",
    "LayerStats",
    "MemoryMetrics",
    "MetricDelta",
    "OperatorStats",
    "ProfileResult",
    "RequestResult",
    "ResultCollector",
    "SystemUtilizationSample",
    "ThroughputMetrics",
    "TokenMetrics",
    "compare_results",
    "load_benchmark_result",
    "load_profile_result",
    "save_benchmark_result",
    "save_profile_result",
]
