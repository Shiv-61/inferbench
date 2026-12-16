"""Unit tests for the native PyTorch inference backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from inferbench.backends.base import move_to_device, resolve_torch_dtype
from inferbench.backends.pytorch import PyTorchBackend, TextGenerationAdapter
from inferbench.core.config import BackendConfig, PrecisionType
from inferbench.core.exceptions import BackendError, InferenceError, ModelLoadError
from inferbench.core.interfaces import InferenceRequest


class _TinyMLP(nn.Module):
    def __init__(self, in_features: int = 8, out_features: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_features, 16), nn.ReLU(), nn.Linear(16, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DummyTokenizer:
    def __call__(
        self, texts: list[str], return_tensors: str = "pt", padding: bool = True
    ) -> dict[str, torch.Tensor]:
        batch = len(texts)
        return {"input_ids": torch.ones((batch, 3), dtype=torch.long)}

    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        return f"decoded-{len(token_ids)}"


class _DummySeq2Seq(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(3, 3)

    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        new_tokens = torch.full((input_ids.shape[0], 4), 7, dtype=torch.long)
        return torch.cat([input_ids, new_tokens], dim=1)


def test_pytorch_backend_callable_model_lifecycle() -> None:
    model = _TinyMLP()
    cfg = BackendConfig(backend="pytorch", device="cpu", batch_size=2, precision=PrecisionType.FP32)
    backend = PyTorchBackend(cfg, model=model)

    with pytest.raises(BackendError):
        backend.generate(InferenceRequest(inputs=torch.randn(2, 8)))

    backend.load()
    assert backend.is_loaded
    assert model.training is False

    backend.warmup([InferenceRequest(inputs=torch.randn(2, 8))])
    resp = backend.generate(InferenceRequest(inputs=torch.randn(2, 8)))
    assert isinstance(resp.output, torch.Tensor)
    assert resp.output.shape == (2, 4)
    assert resp.model_latency_ms is not None and resp.model_latency_ms >= 0.0
    assert resp.input_tokens is None
    assert resp.output_tokens is None

    meta = backend.get_metadata()
    assert meta["backend"] == "pytorch"
    assert meta["parameter_count"] == sum(p.numel() for p in model.parameters())

    backend.unload()
    assert not backend.is_loaded


def test_pytorch_backend_inferred_input_and_torchscript_file(tmp_path: Path) -> None:
    model = _TinyMLP(in_features=6, out_features=2)
    scripted = torch.jit.script(model)
    artifact = tmp_path / "model.pt"
    scripted.save(str(artifact))

    cfg = BackendConfig(
        backend="pytorch",
        model=str(artifact),
        device="cpu",
        batch_size=3,
        extra={"input_shape": [6]},
    )
    with PyTorchBackend(cfg) as backend:
        resp = backend.generate(InferenceRequest())
        assert resp.output.shape == (3, 2)


def test_pytorch_backend_text_generation_adapter() -> None:
    model = _DummySeq2Seq()
    tok = _DummyTokenizer()
    cfg = BackendConfig(backend="pytorch", device="cpu", batch_size=2, max_tokens=4)
    backend = PyTorchBackend(cfg, model=model, adapter=TextGenerationAdapter(tok))
    backend.load()
    resp = backend.generate(InferenceRequest(prompt="hello"))
    assert resp.text == "decoded-4"
    assert resp.input_tokens == 6
    assert resp.output_tokens == 8
    assert resp.tokens_estimated is False
    backend.unload()


def test_pytorch_backend_load_errors_and_cuda_guard(tmp_path: Path) -> None:
    missing = BackendConfig(backend="pytorch", model=str(tmp_path / "missing.pt"), device="cpu")
    with pytest.raises(ModelLoadError):
        PyTorchBackend(missing).load()

    no_model = BackendConfig(backend="pytorch", device="cpu")
    with pytest.raises(ModelLoadError):
        PyTorchBackend(no_model).load()

    if not torch.cuda.is_available():
        cuda_cfg = BackendConfig(backend="pytorch", device="cuda")
        with pytest.raises(ModelLoadError):
            PyTorchBackend(cuda_cfg, model=_TinyMLP()).load()


def test_pytorch_backend_rejects_unsafe_pickle_by_default(tmp_path: Path) -> None:
    pickled = tmp_path / "pickled_model.pt"
    torch.save(_TinyMLP(in_features=4, out_features=2), str(pickled))

    safe_cfg = BackendConfig(backend="pytorch", model=str(pickled), device="cpu")
    with pytest.raises(ModelLoadError, match="allow_unsafe_load=True"):
        PyTorchBackend(safe_cfg).load()

    unsafe_cfg = BackendConfig(
        backend="pytorch",
        model=str(pickled),
        device="cpu",
        allow_unsafe_load=True,
        extra={"input_shape": [4]},
    )
    with PyTorchBackend(unsafe_cfg) as backend:
        resp = backend.generate(InferenceRequest())
        assert resp.output.shape == (1, 2)


async def test_pytorch_backend_async_fallback_and_helpers() -> None:
    assert resolve_torch_dtype(PrecisionType.FP32, "cpu") == torch.float32
    assert resolve_torch_dtype(PrecisionType.FP16, "cuda") == torch.float16
    assert resolve_torch_dtype(PrecisionType.BF16, "cpu") == torch.bfloat16
    assert resolve_torch_dtype(PrecisionType.INT8, "cpu") == torch.int8
    assert resolve_torch_dtype(PrecisionType.AUTO, "cuda") == torch.float16

    nested = {"a": [torch.zeros(2), (torch.ones(2), "keep")]}
    moved = move_to_device(nested, "cpu")
    assert moved["a"][0].device.type == "cpu"
    assert moved["a"][1][1] == "keep"

    cfg = BackendConfig(backend="pytorch", device="cpu", precision=PrecisionType.BF16)
    with PyTorchBackend(cfg, model=_TinyMLP(in_features=4, out_features=2)) as backend:
        resp = await backend.generate_async(InferenceRequest(inputs=torch.randn(1, 4)))
        assert resp.output.shape == (1, 2)


def test_pytorch_backend_inference_error_wrapped() -> None:
    def _boom(_x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("shape mismatch")

    backend = PyTorchBackend(BackendConfig(backend="pytorch", device="cpu"), model=_boom)
    backend.load()
    with pytest.raises(InferenceError, match="shape mismatch"):
        backend.generate(InferenceRequest(inputs=torch.randn(1, 4)))
    backend.unload()
