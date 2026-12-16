"""Process-level CPU and RSS memory monitor."""

from __future__ import annotations

import os
import threading
from typing import Any

import psutil

from inferbench.core.interfaces import BaseMonitor
from inferbench.core.lifecycle import utc_now_iso

_BYTES_PER_MB = 1024.0 * 1024.0


class ProcessMonitor(BaseMonitor):
    """Background monitor sampling process CPU utilization and RSS memory."""

    def __init__(self, interval_seconds: float = 0.25) -> None:
        self.interval_seconds = max(0.01, interval_seconds)
        self._proc = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._samples: list[dict[str, Any]] = []
        self._peak_rss_mb: float = 0.0

    def _collect_sample(self) -> dict[str, Any]:
        rss_mb = float(self._proc.memory_info().rss) / _BYTES_PER_MB
        cpu_pct = float(self._proc.cpu_percent(interval=None))
        return {
            "timestamp": utc_now_iso(),
            "process_cpu_percent": cpu_pct,
            "process_rss_mb": rss_mb,
        }

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            sample = self._collect_sample()
            with self._lock:
                self._samples.append(sample)
                self._peak_rss_mb = max(self._peak_rss_mb, sample["process_rss_mb"])

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        # Prime cpu_percent baseline.
        self._proc.cpu_percent(interval=None)
        initial = self._collect_sample()
        with self._lock:
            self._samples = [initial]
            self._peak_rss_mb = initial["process_rss_mb"]
        self._thread = threading.Thread(target=self._loop, daemon=True, name="inferbench-proc-mon")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def snapshot(self) -> dict[str, Any]:
        latest = self._collect_sample()
        with self._lock:
            self._peak_rss_mb = max(self._peak_rss_mb, latest["process_rss_mb"])
            return {
                "latest": latest,
                "peak_rss_mb": self._peak_rss_mb,
                "samples": list(self._samples),
            }
