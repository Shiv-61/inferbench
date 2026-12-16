"""Unit tests for system, process, and GPU monitors."""

from __future__ import annotations

import time

from inferbench.monitoring.gpu_monitor import GPUMonitor
from inferbench.monitoring.process_monitor import ProcessMonitor
from inferbench.monitoring.system_monitor import SystemMonitor


def test_process_and_system_monitors_collect_timestamped_samples() -> None:
    proc_mon = ProcessMonitor(interval_seconds=0.02)
    sys_mon = SystemMonitor(interval_seconds=0.02)

    proc_mon.start()
    sys_mon.start()
    time.sleep(0.07)
    proc_mon.stop()
    sys_mon.stop()

    proc_snap = proc_mon.snapshot()
    assert proc_snap["peak_rss_mb"] > 0.0
    assert len(proc_snap["samples"]) >= 2
    assert "timestamp" in proc_snap["samples"][0]

    sys_snap = sys_mon.snapshot()
    assert sys_snap["peak_rss_mb"] > 0.0
    assert len(sys_snap["samples"]) >= 2


def test_gpu_monitor_graceful_on_cpu_or_gpu() -> None:
    gpu_mon = GPUMonitor(interval_seconds=0.02, use_nvml=True)
    gpu_mon.start()
    time.sleep(0.05)
    gpu_mon.stop()
    snap = gpu_mon.snapshot()
    assert "current" in snap
    assert "samples" in snap


def test_monitors_idempotent_start_and_thread_cleanup() -> None:
    for mon in (
        ProcessMonitor(interval_seconds=0.02),
        SystemMonitor(interval_seconds=0.02),
        GPUMonitor(interval_seconds=0.02, use_nvml=False),
    ):
        mon.stop()  # Safe before start
        mon.start()
        first_thread = mon._thread
        mon.start()  # Idempotent when already running
        assert mon._thread is first_thread
        mon.stop()
        assert mon._thread is None
        assert first_thread is not None and not first_thread.is_alive()
