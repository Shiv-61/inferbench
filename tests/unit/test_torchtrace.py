"""Unit tests for TorchTrace PyTorch profiling engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from inferbench import TorchTrace
from inferbench.core.exceptions import ProfilingError
from inferbench.profiling.operator_profiler import OperatorProfiler
from inferbench.results.models import OperatorStats


class _NestedRepeatedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.Linear(16, 16), nn.ReLU())
        self.head = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call self.block twice to verify repeated invocation counting.
        h = self.block(x)
        h = self.block(h)
        return self.head(h)


def test_torchtrace_cpu_profiling_layers_and_trace_export(tmp_path: Path) -> None:
    model = _NestedRepeatedModel()
    x = torch.randn(4, 16)
    trace_file = tmp_path / "trace.json"

    profiler = TorchTrace(
        model=model,
        activities=["cpu", "cuda"],  # Verifies graceful fallback when CUDA is unavailable
        record_shapes=True,
        profile_memory=True,
        profile_layers=True,
        sampling_interval_seconds=0.02,
        trace_output_path=trace_file,
    )

    with profiler:
        out = model(x)
    assert out.shape == (4, 4)

    res = profiler.result
    assert "cpu" in res.activities
    assert res.duration_ms > 0.0
    assert len(res.operators) > 0
    assert res.memory.process_rss_mb > 0.0

    # Verify nested and repeated invocation counts
    layer_map = {layer.module_name: layer for layer in res.layers}
    assert "block" in layer_map
    assert layer_map["block"].call_count == 2
    assert layer_map["head"].call_count == 1
    assert layer_map["head"].input_shapes == [[4, 16]]
    assert layer_map["head"].output_shapes == [[4, 4]]

    # Verify hooks were completely removed after exiting context manager
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0
        assert len(mod._forward_pre_hooks) == 0

    # Verify Chrome trace JSON exists and parses
    assert trace_file.exists()
    trace_data = json.loads(trace_file.read_text(encoding="utf-8"))
    assert "traceEvents" in trace_data

    # Verify text and JSON reports
    text_rep = profiler.report(format="text")
    assert "TorchTrace Profile Report" in text_rep
    json_rep = profiler.report(format="json", output_path=tmp_path / "profile.json")
    assert json.loads(json_rep)["duration_ms"] > 0.0


def test_torchtrace_hook_cleanup_on_exception() -> None:
    class _FailingModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = self.fc(x)
            raise ValueError("forward boom")

    model = _FailingModel()
    profiler = TorchTrace(model=model, activities=["cpu"], track_system_metrics=False)

    with pytest.raises(ValueError, match="forward boom"), profiler:
        model(torch.randn(2, 8))

    # Hooks must be removed even when forward() raises.
    for mod in model.modules():
        assert len(mod._forward_hooks) == 0
        assert len(mod._forward_pre_hooks) == 0


def test_torchtrace_without_model_and_error_guards() -> None:
    profiler = TorchTrace(model=None, activities=["cpu"], track_system_metrics=False)
    with pytest.raises(ProfilingError):
        _ = profiler.result

    with profiler:
        _ = torch.matmul(torch.randn(8, 8), torch.randn(8, 8))

    assert len(profiler.result.operators) > 0
    assert profiler.result.layers == []


def test_torchtrace_explicit_start_stop_and_error_states(tmp_path: Path) -> None:
    profiler = TorchTrace(model=None, activities=["cpu"], track_system_metrics=False)
    with pytest.raises(ProfilingError, match="not currently running"):
        profiler.stop()
    with pytest.raises(ProfilingError, match=r"No torch\.profiler session"):
        profiler.export_trace(tmp_path / "none.json")

    profiler.start()
    with pytest.raises(ProfilingError, match="already running"):
        profiler.start()

    _ = torch.randn(4, 4) @ torch.randn(4, 4)
    res = profiler.stop()
    assert res.duration_ms > 0.0
    # Calling stop() again returns cached result idempotently
    assert profiler.stop() is res

    with pytest.raises(ProfilingError, match="Unsupported TorchTrace report format"):
        profiler.report(format="xml")


def test_operator_profiler_cuda_bottlenecks() -> None:
    op_prof = OperatorProfiler()
    ops = [
        OperatorStats(name="aten::mm", call_count=10, cpu_self_us=5000.0, cuda_self_us=8000.0),
        OperatorStats(name="aten::add", call_count=10, cpu_self_us=1000.0, cuda_self_us=2000.0),
    ]
    notes = op_prof.identify_bottlenecks(ops)
    assert any("CPU hotspot operator 'aten::mm'" in n for n in notes)
    assert any("CUDA hotspot operator 'aten::mm'" in n for n in notes)
