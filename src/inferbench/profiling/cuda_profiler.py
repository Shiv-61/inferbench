"""CUDA profiling coordination and GPU telemetry collection for TorchTrace."""

from __future__ import annotations

import contextlib

import torch

from inferbench.metrics.gpu import collect_gpu_stats
from inferbench.results.models import GPUStats


class CUDAProfiler:
    """Coordinates CUDA synchronization and device telemetry around profiled runs."""

    def __init__(self, *, use_nvml: bool = True) -> None:
        self.use_nvml = use_nvml
        self.cuda_available = bool(torch.cuda.is_available())

    def synchronize(self) -> None:
        if self.cuda_available:
            with contextlib.suppress(Exception):
                torch.cuda.synchronize()

    def start(self) -> None:
        self.synchronize()

    def stop(self) -> list[GPUStats]:
        self.synchronize()
        return collect_gpu_stats(use_nvml=self.use_nvml)
