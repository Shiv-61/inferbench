"""Executable example: TorchTrace operator-level profiling and bottleneck extraction."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from inferbench import TorchTrace


class TwoStageMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(nn.Linear(128, 256), nn.ReLU())
        self.stage2 = nn.Sequential(nn.Linear(256, 64), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage2(self.stage1(x))


def main() -> None:
    torch.manual_seed(0)
    model = TwoStageMLP().eval()
    x = torch.randn(32, 128)

    out_dir = Path("profile_output")
    out_dir.mkdir(parents=True, exist_ok=True)
    op_json = out_dir / "operator_profile_result.json"

    profiler = TorchTrace(
        model=model,
        activities=["cpu", "cuda"],
        record_shapes=True,
        profile_memory=True,
        profile_layers=True,
        top_k_operators=15,
    )
    with profiler, torch.inference_mode():
        for _ in range(5):
            _ = model(x)

    res = profiler.result
    res.save_json(op_json)

    print(f"Captured {len(res.operators)} operator(s) via torch.profiler:")
    for op in res.operators[:8]:
        print(
            f"  {op.name:<30} calls={op.call_count:<4} "
            f"cpu_total={op.cpu_total_us / 1000.0:.3f}ms "
            f"cpu_self={op.cpu_self_us / 1000.0:.3f}ms "
            f"shapes={op.input_shapes[:2]}"
        )
    print("\nBottlenecks:")
    for note in res.bottlenecks:
        print(f"  - {note}")
    print(f"\nSaved operator profile JSON: {op_json}")


if __name__ == "__main__":
    main()
