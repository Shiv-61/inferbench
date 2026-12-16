"""Combined system CPU, process RSS/CPU, and optional GPU background monitor."""

from __future__ import annotations

import os
import threading
from typing import Any

import psutil

from inferbench.core.interfaces import BaseMonitor
from inferbench.core.lifecycle import utc_now_iso
from inferbench.results.models import SystemUtilizationSample

_BYTES_PER_MB = 1024.0 * 1024.0


class SystemMonitor(BaseMonitor):
    """Samples system CPU%, process CPU%, and process RSS on a background thread."""

    def __init__(self, interval_seconds: float = 0.25) -> None:
        self.interval_seconds = max(0.01, interval_seconds)
        self._proc = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._samples: list[SystemUtilizationSample] = []
        self._peak_rss_mb: float = 0.0

    def _sample(self) -> SystemUtilizationSample:
        rss_mb = float(self._proc.memory_info().rss) / _BYTES_PER_MB
        proc_cpu = float(self._proc.cpu_percent(interval=None))
        sys_cpu = float(psutil.cpu_percent(interval=None))
        return SystemUtilizationSample(
            timestamp=utc_now_iso(),
            process_cpu_percent=proc_cpu,
            system_cpu_percent=sys_cpu,
            process_rss_mb=rss_mb,
        )

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            s = self._sample()
            with self._lock:
                self._samples.append(s)
                self._peak_rss_mb = max(self._peak_rss_mb, s.process_rss_mb)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._proc.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        first = self._sample()
        with self._lock:
            self._samples = [first]
            self._peak_rss_mb = first.process_rss_mb
        self._thread = threading.Thread(target=self._loop, daemon=True, name="inferbench-sys-mon")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "peak_rss_mb": self._peak_rss_mb,
                "samples": list(self._samples),
            }
