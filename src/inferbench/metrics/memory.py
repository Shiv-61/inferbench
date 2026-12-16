"""CPU process memory, system memory, and PyTorch CUDA memory telemetry."""

from __future__ import annotations

import os
import resource
import sys

import psutil

from inferbench.results.models import MemoryMetrics

_BYTES_PER_MB = 1024.0 * 1024.0


def _get_rusage_peak_rss_mb() -> float:
    """Return OS-reported process peak RSS in megabytes where supported."""
    try:
        max_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes; Linux and BSD report kilobytes.
        if sys.platform == "darwin":
            return max_rss / _BYTES_PER_MB
        return max_rss / 1024.0
    except Exception:
        return 0.0


def collect_memory_metrics(
    *,
    peak_rss_mb: float | None = None,
    device_index: int | None = None,
) -> MemoryMetrics:
    """Collect process CPU memory, system memory, and PyTorch CUDA memory stats."""
    proc = psutil.Process(os.getpid())
    rss_mb = float(proc.memory_info().rss) / _BYTES_PER_MB
    vmem = psutil.virtual_memory()
    sys_total_mb = float(vmem.total) / _BYTES_PER_MB
    sys_avail_mb = float(vmem.available) / _BYTES_PER_MB

    os_peak_mb = _get_rusage_peak_rss_mb()
    candidates = [rss_mb, os_peak_mb]
    if peak_rss_mb is not None:
        candidates.append(peak_rss_mb)
    resolved_peak_rss = max(candidates)

    cuda_available = False
    cuda_allocated_mb = 0.0
    cuda_reserved_mb = 0.0
    cuda_peak_allocated_mb = 0.0
    cuda_peak_reserved_mb = 0.0

    try:
        import torch

        if torch.cuda.is_available():
            cuda_available = True
            idx = torch.cuda.current_device() if device_index is None else device_index
            cuda_allocated_mb = float(torch.cuda.memory_allocated(idx)) / _BYTES_PER_MB
            cuda_reserved_mb = float(torch.cuda.memory_reserved(idx)) / _BYTES_PER_MB
            cuda_peak_allocated_mb = float(torch.cuda.max_memory_allocated(idx)) / _BYTES_PER_MB
            cuda_peak_reserved_mb = float(torch.cuda.max_memory_reserved(idx)) / _BYTES_PER_MB
    except Exception:
        pass

    return MemoryMetrics(
        process_rss_mb=rss_mb,
        peak_process_rss_mb=resolved_peak_rss,
        system_memory_total_mb=sys_total_mb,
        system_memory_available_mb=sys_avail_mb,
        cuda_available=cuda_available,
        cuda_allocated_mb=cuda_allocated_mb,
        cuda_reserved_mb=cuda_reserved_mb,
        cuda_peak_allocated_mb=cuda_peak_allocated_mb,
        cuda_peak_reserved_mb=cuda_peak_reserved_mb,
    )


def reset_cuda_peak_memory_stats(device_index: int | None = None) -> None:
    """Reset PyTorch CUDA peak memory counters if CUDA is available."""
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device() if device_index is None else device_index
            torch.cuda.reset_peak_memory_stats(idx)
    except Exception:
        pass
