"""Executable example: profiling a PyTorch model with TorchTrace."""

from __future__ import annotations

import torch
from torch import nn

from inferbench import TorchTrace


class ToyTransformerBlock(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))


def main() -> None:
    model = ToyTransformerBlock().eval()
    x = torch.randn(8, 16, 64)

    profiler = TorchTrace(
        model=model,
        activities=["cpu", "cuda"],
        record_shapes=True,
        profile_memory=True,
        profile_layers=True,
    )
    with profiler, torch.inference_mode():
        _ = model(x)

    print(profiler.report(format="text"))


if __name__ == "__main__":
    main()
