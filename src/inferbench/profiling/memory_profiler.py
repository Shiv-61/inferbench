"""CPU and CUDA memory profiling helpers for TorchTrace."""

from __future__ import annotations

from inferbench.metrics.memory import collect_memory_metrics, reset_cuda_peak_memory_stats
from inferbench.results.models import MemoryMetrics


class MemoryProfiler:
    """Tracks process RSS, system memory, and PyTorch allocated/reserved CUDA memory."""

    def __init__(self) -> None:
        self._before: MemoryMetrics | None = None
        self._after: MemoryMetrics | None = None

    def start(self) -> None:
        reset_cuda_peak_memory_stats()
        self._before = collect_memory_metrics()

    def stop(self, *, peak_rss_mb: float | None = None) -> MemoryMetrics:
        candidates = [peak_rss_mb] if peak_rss_mb is not None else []
        if self._before is not None:
            candidates.append(self._before.peak_process_rss_mb)
        resolved_peak = max(candidates) if candidates else None
        self._after = collect_memory_metrics(peak_rss_mb=resolved_peak)
        return self._after

    @property
    def before(self) -> MemoryMetrics | None:
        return self._before

    @property
    def after(self) -> MemoryMetrics | None:
        return self._after
