"""Shared abstract base implementation and helpers for inference backends."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from inferbench.core.config import BackendConfig, PrecisionType
from inferbench.core.exceptions import BackendError
from inferbench.core.interfaces import BaseBackend, InferenceRequest, InferenceResponse
from inferbench.core.lifecycle import get_logger, resolve_device

logger = get_logger("inferbench.backends")


class AbstractBackend(BaseBackend):
    """Convenience base class with lifecycle tracking, device resolution, and async fallback."""

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self.resolved_device = resolve_device(config.device)
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def ensure_loaded(self) -> None:
        if not self._loaded:
            raise BackendError(f"Backend '{self.name}' is not loaded. Call load() first.")

    def warmup(self, sample_requests: Sequence[InferenceRequest] | None = None) -> None:
        """Run warm-up requests using provided samples or a minimal default request."""
        self.ensure_loaded()
        requests = list(sample_requests) if sample_requests else [InferenceRequest(prompt="Warmup")]
        for req in requests:
            self.generate(req)

    async def generate_async(self, request: InferenceRequest) -> InferenceResponse:
        """Default async wrapper executing synchronous generate() in a worker thread."""
        return await asyncio.to_thread(self.generate, request)

    def __enter__(self) -> AbstractBackend:
        if not self._loaded:
            self.load()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unload()


def resolve_torch_dtype(precision: PrecisionType, device: str) -> Any:
    """Map PrecisionType to a torch.dtype safely without assuming CUDA."""
    import torch

    if precision == PrecisionType.FP32:
        return torch.float32
    if precision == PrecisionType.FP16:
        return torch.float16
    if precision == PrecisionType.BF16:
        return torch.bfloat16
    if precision == PrecisionType.INT8:
        return torch.int8
    # AUTO: use float16 on CUDA by default only if explicitly chosen; otherwise float32 for safety
    if device.startswith("cuda"):
        return torch.float16
    return torch.float32


def move_to_device(obj: Any, device: str) -> Any:
    """Recursively move PyTorch tensors inside nested containers to target device."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(move_to_device(item, device) for item in obj)
    if isinstance(obj, list):
        return [move_to_device(item, device) for item in obj]
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    return obj


def synchronize_if_cuda(device: str) -> None:
    """Synchronize CUDA device before/after timed regions when executing on CUDA."""
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)
