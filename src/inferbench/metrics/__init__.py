"""Metrics computation and aggregation utilities."""

from inferbench.metrics.aggregation import aggregate_benchmark_metrics
from inferbench.metrics.gpu import collect_gpu_stats, is_nvml_available
from inferbench.metrics.latency import (
    aggregate_latency_metrics,
    compute_latency_summary,
    compute_tpot_ms,
)
from inferbench.metrics.memory import collect_memory_metrics, reset_cuda_peak_memory_stats
from inferbench.metrics.throughput import compute_throughput_metrics
from inferbench.metrics.tokens import compute_token_metrics

__all__ = [
    "aggregate_benchmark_metrics",
    "aggregate_latency_metrics",
    "collect_gpu_stats",
    "collect_memory_metrics",
    "compute_latency_summary",
    "compute_throughput_metrics",
    "compute_token_metrics",
    "compute_tpot_ms",
    "is_nvml_available",
    "reset_cuda_peak_memory_stats",
]
