"""Automated validation tests for TorchTrace CPU profiling, hooks, memory, and overhead."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from inferbench import TorchTrace


class _ValidationNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(16, 32), nn.ReLU())
        self.head = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def test_torchtrace_full_cpu_validation_and_overhead(tmp_path: Path) -> None:
    model = _ValidationNet().eval()
    x = torch.randn(8, 16)
    iters = 10

    with torch.inference_mode():
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(x)
        unprofiled_ms = (time.perf_counter() - t0) * 1000.0

    trace_path = tmp_path / "trace.json"
    profiler = TorchTrace(
        model=model,
        activities=["cpu", "cuda"],
        record_shapes=True,
        profile_memory=True,
        profile_layers=True,
        track_system_metrics=True,
        sampling_interval_seconds=0.02,
        trace_output_path=trace_path,
    )

    with profiler, torch.inference_mode():
        for _ in range(iters):
            _ = model(x)

    res = profiler.result
    assert res.activities == ["cpu"]
    assert res.cuda_enabled is False
    assert res.duration_ms > 0.0
    assert unprofiled_ms >= 0.0

    # Operator-level profiling via torch.profiler
    assert len(res.operators) > 0
    assert any("aten::" in op.name for op in res.operators)

    # Module-level forward hooks + input/output shapes
    layer_map = {layer.module_name: layer for layer in res.layers}
    assert layer_map["encoder"].call_count == iters
    assert layer_map["encoder"].input_shapes == [[8, 16]]
    assert layer_map["encoder"].output_shapes == [[8, 32]]
    assert layer_map["head"].input_shapes == [[8, 32]]
    assert layer_map["head"].output_shapes == [[8, 4]]

    # CPU memory & system memory distinction
    assert res.memory.process_rss_mb > 0.0
    assert res.memory.peak_process_rss_mb >= res.memory.process_rss_mb
    assert res.memory.system_memory_total_mb >= res.memory.process_rss_mb
    assert res.memory.cuda_available is False
    assert res.memory.cuda_allocated_mb == 0.0
    assert res.memory.cuda_reserved_mb == 0.0

    # Chrome trace export
    assert trace_path.exists()
    trace_json = json.loads(trace_path.read_text(encoding="utf-8"))
    assert "traceEvents" in trace_json

    # Cleanup after normal execution
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0
        assert len(mod._forward_pre_hooks) == 0


def test_torchtrace_cleanup_on_model_exception() -> None:
    class _ExplodingNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = self.fc(x)
            raise RuntimeError("boom inside forward")

    model = _ExplodingNet().eval()
    profiler = TorchTrace(model=model, activities=["cpu"], profile_layers=True)

    with pytest.raises(RuntimeError, match="boom inside forward"), profiler:
        _ = model(torch.randn(2, 8))

    for mod in model.modules():
        assert len(mod._forward_hooks) == 0
        assert len(mod._forward_pre_hooks) == 0


def test_torchtrace_cuda_memory_allocated_vs_reserved_mocked() -> None:
    from inferbench.metrics.memory import collect_memory_metrics

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(torch.cuda, "memory_allocated", return_value=128 * 1024 * 1024),
        patch.object(torch.cuda, "memory_reserved", return_value=256 * 1024 * 1024),
        patch.object(torch.cuda, "max_memory_allocated", return_value=192 * 1024 * 1024),
        patch.object(torch.cuda, "max_memory_reserved", return_value=320 * 1024 * 1024),
    ):
        mem = collect_memory_metrics()
        assert mem.cuda_available is True
        assert mem.cuda_allocated_mb == pytest.approx(128.0)
        assert mem.cuda_reserved_mb == pytest.approx(256.0)
        assert mem.cuda_peak_allocated_mb == pytest.approx(192.0)
        assert mem.cuda_peak_reserved_mb == pytest.approx(320.0)
        assert mem.cuda_reserved_mb > mem.cuda_allocated_mb
