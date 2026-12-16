"""GPU telemetry collection via optional NVML (pynvml) with PyTorch CUDA fallback."""

from __future__ import annotations

import contextlib

from inferbench.core.lifecycle import utc_now_iso
from inferbench.results.models import GPUStats

_BYTES_PER_MB = 1024.0 * 1024.0


def is_nvml_available() -> bool:
    """Return True if pynvml can be imported."""
    try:
        import pynvml  # noqa: F401

        return True
    except ImportError:
        return False


def collect_gpu_stats(*, use_nvml: bool = True) -> list[GPUStats]:
    """Collect GPU device statistics gracefully without failing on CPU-only hosts."""
    timestamp = utc_now_iso()

    if use_nvml:
        nvml_stats = _collect_via_nvml(timestamp)
        if nvml_stats is not None:
            return nvml_stats

    return _collect_via_torch(timestamp)


def _collect_via_nvml(timestamp: str) -> list[GPUStats] | None:
    try:
        import pynvml
    except ImportError:
        return None

    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        count = int(pynvml.nvmlDeviceGetCount())
        stats: list[GPUStats] = []
        for idx in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)

            util_gpu: float | None = None
            util_mem: float | None = None
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                util_gpu = float(util.gpu)
                util_mem = float(util.memory)
            except Exception:
                pass

            mem_used_mb: float | None = None
            mem_total_mb: float | None = None
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                mem_used_mb = float(mem.used) / _BYTES_PER_MB
                mem_total_mb = float(mem.total) / _BYTES_PER_MB
                if util_mem is None and mem.total > 0:
                    util_mem = (float(mem.used) / float(mem.total)) * 100.0
            except Exception:
                pass

            temp_c: float | None = None
            with contextlib.suppress(Exception):
                temp_c = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))

            power_w: float | None = None
            with contextlib.suppress(Exception):
                power_w = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0

            stats.append(
                GPUStats(
                    device_index=idx,
                    name=name,
                    utilization_percent=util_gpu,
                    memory_used_mb=mem_used_mb,
                    memory_total_mb=mem_total_mb,
                    memory_utilization_percent=util_mem,
                    temperature_celsius=temp_c,
                    power_watts=power_w,
                    timestamp=timestamp,
                    source="pynvml",
                )
            )
        return stats
    except Exception:
        return None
    finally:
        if initialized:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()


def _collect_via_torch(timestamp: str) -> list[GPUStats]:
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        count = int(torch.cuda.device_count())
        stats: list[GPUStats] = []
        for idx in range(count):
            name = str(torch.cuda.get_device_name(idx))
            mem_used_mb: float | None = None
            mem_total_mb: float | None = None
            mem_util: float | None = None
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
                used_bytes = max(0, total_bytes - free_bytes)
                mem_used_mb = float(used_bytes) / _BYTES_PER_MB
                mem_total_mb = float(total_bytes) / _BYTES_PER_MB
                if total_bytes > 0:
                    mem_util = (float(used_bytes) / float(total_bytes)) * 100.0
            except Exception:
                props = torch.cuda.get_device_properties(idx)
                mem_total_mb = float(props.total_memory) / _BYTES_PER_MB

            stats.append(
                GPUStats(
                    device_index=idx,
                    name=name,
                    utilization_percent=None,
                    memory_used_mb=mem_used_mb,
                    memory_total_mb=mem_total_mb,
                    memory_utilization_percent=mem_util,
                    timestamp=timestamp,
                    source="torch.cuda",
                )
            )
        return stats
    except Exception:
        return []
