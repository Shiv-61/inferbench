"""CPU activity configuration and CPU utilization tracking for TorchTrace."""

from __future__ import annotations

import time

from inferbench.monitoring.system_monitor import SystemMonitor
from inferbench.results.models import SystemUtilizationSample


class CPUProfiler:
    """Tracks CPU wall time and background process/system CPU utilization."""

    def __init__(
        self,
        *,
        track_system_metrics: bool = True,
        sampling_interval_seconds: float = 0.1,
    ) -> None:
        self.track_system_metrics = track_system_metrics
        self._monitor = (
            SystemMonitor(interval_seconds=sampling_interval_seconds)
            if track_system_metrics
            else None
        )
        self._start_perf: float | None = None
        self._duration_ms: float = 0.0

    def start(self) -> None:
        self._start_perf = time.perf_counter()
        if self._monitor is not None:
            self._monitor.start()

    def stop(self) -> tuple[float, list[SystemUtilizationSample]]:
        elapsed_ms = (
            (time.perf_counter() - self._start_perf) * 1000.0
            if self._start_perf is not None
            else 0.0
        )
        self._duration_ms = max(0.0, elapsed_ms)
        samples: list[SystemUtilizationSample] = []
        if self._monitor is not None:
            self._monitor.stop()
            snap = self._monitor.snapshot()
            raw = snap.get("samples", [])
            samples = [
                s if isinstance(s, SystemUtilizationSample) else SystemUtilizationSample(**s)
                for s in raw
            ]
        return self._duration_ms, samples
