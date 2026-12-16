"""Integration test verifying CPU-only operation with optional dependencies absent."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from torch import nn

from inferbench import Benchmark, TorchTrace


class _CPUIntegrationNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(12, 24), nn.ReLU(), nn.Linear(24, 6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def test_cpu_only_end_to_end_without_optional_dependencies(tmp_path: Path) -> None:
    real_import = builtins.__import__

    def _block_optional(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"transformers", "vllm", "pynvml", "prometheus_client"}:
            raise ImportError(f"Blocked optional dependency: {name}")
        return real_import(name, *args, **kwargs)

    model = _CPUIntegrationNet()
    sample = torch.randn(3, 12)

    with (
        patch.object(builtins, "__import__", side_effect=_block_optional),
        patch.object(torch.cuda, "is_available", return_value=False),
    ):
        bm = Benchmark(
            backend="pytorch",
            model=model,
            device="auto",
            warmup_iterations=1,
            measurement_iterations=5,
        )
        bm_res = bm.run(inputs=[sample])
        assert bm_res.device == "cpu"
        assert bm_res.throughput.completed_requests == 5
        assert bm_res.memory.cuda_available is False
        assert bm_res.gpu_stats == []

        json_path = tmp_path / "cpu_report.json"
        bm_res.report(format="json", output_path=json_path)
        assert json_path.exists()

        profiler = TorchTrace(model=model, activities=["cpu", "cuda"], profile_layers=True)
        with profiler, torch.inference_mode():
            _ = model(sample)
        assert profiler.result.activities == ["cpu"]
        assert profiler.result.cuda_enabled is False
        assert len(profiler.result.layers) > 0
        # Ensure all modules have zero remaining hooks
        for mod in model.modules():
            assert len(mod._forward_hooks) == 0
            assert len(mod._forward_pre_hooks) == 0
