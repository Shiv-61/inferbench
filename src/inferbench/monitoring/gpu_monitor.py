"""Background GPU telemetry monitor (approximate sampling via NVML or PyTorch)."""

from __future__ import annotations

import threading
from typing import Any

from inferbench.core.interfaces import BaseMonitor
from inferbench.metrics.gpu import collect_gpu_stats
from inferbench.results.models import GPUStats


class GPUMonitor(BaseMonitor):
    """Background monitor polling GPU utilization and memory at fixed intervals.

    Note: Sampling-based GPU utilization is approximate and may miss short-lived spikes.
    """

    def __init__(self, interval_seconds: float = 0.25, *, use_nvml: bool = True) -> None:
        self.interval_seconds = max(0.01, interval_seconds)
        self.use_nvml = use_nvml
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._samples: list[GPUStats] = []

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            stats = collect_gpu_stats(use_nvml=self.use_nvml)
            if stats:
                with self._lock:
                    self._samples.extend(stats)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        initial = collect_gpu_stats(use_nvml=self.use_nvml)
        with self._lock:
            self._samples = list(initial)
        self._thread = threading.Thread(target=self._loop, daemon=True, name="inferbench-gpu-mon")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def snapshot(self) -> dict[str, Any]:
        current = collect_gpu_stats(use_nvml=self.use_nvml)
        with self._lock:
            return {
                "current": [s.model_dump(mode="json") for s in current],
                "samples": [s.model_dump(mode="json") for s in self._samples],
            }
