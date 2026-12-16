"""Unit tests for Transformers, vLLM, and OpenAI-compatible backends using mocks."""

from __future__ import annotations

import builtins
import json
import sys
import types
from typing import Any
from unittest.mock import patch

import httpx
import pytest
import torch

from inferbench.backends.openai_api import OpenAICompatibleBackend
from inferbench.backends.transformers import TransformersBackend
from inferbench.backends.vllm import VLLMBackend
from inferbench.core.config import BackendConfig
from inferbench.core.exceptions import (
    BenchmarkTimeoutError,
    DependencyError,
    InferenceError,
    ModelLoadError,
    RateLimitError,
)
from inferbench.core.interfaces import InferenceRequest


def test_transformers_missing_dependency_raises_actionable_error() -> None:
    real_import = builtins.__import__

    def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "transformers":
            raise ImportError("No module named 'transformers'")
        return real_import(name, *args, **kwargs)

    backend = TransformersBackend(
        BackendConfig(backend="transformers", model="local/model", device="cpu")
    )
    with (
        patch.object(builtins, "__import__", side_effect=_fake_import),
        pytest.raises(DependencyError, match='pip install "inferbench\\[transformers\\]"'),
    ):
        backend.load()


def test_transformers_mocked_offline_and_generation() -> None:
    captured: dict[str, Any] = {}

    class _FakeTok:
        pad_token_id = None
        eos_token_id = 2
        eos_token = "</s>"
        pad_token = None

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeTok:
            captured["tok_kwargs"] = kwargs
            return cls()

        def __call__(
            self, texts: list[str], return_tensors: str = "pt", padding: bool = True
        ) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1, 2, 3]] * len(texts))}

        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            return f"generated({len(ids)})"

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Linear(4, 4)
            self.config = types.SimpleNamespace(model_type="qwen2")

        @property
        def device(self) -> torch.device:
            return torch.device("cpu")

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeModel:
            captured["model_kwargs"] = kwargs
            return cls()

        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            new_toks = torch.tensor([[9, 10]] * input_ids.shape[0])
            return torch.cat([input_ids, new_toks], dim=1)

    fake_tf = types.SimpleNamespace(
        AutoTokenizer=_FakeTok,
        AutoModelForCausalLM=_FakeModel,
    )

    with patch.dict(sys.modules, {"transformers": fake_tf}):
        cfg = BackendConfig(
            backend="transformers", model="Qwen/Qwen2.5-0.5B-Instruct", device="cpu"
        )
        backend = TransformersBackend(cfg)
        backend.load()
        assert captured["model_kwargs"]["local_files_only"] is True
        resp = backend.generate(InferenceRequest(prompt="hello", max_tokens=16))
        assert resp.text == "generated(2)"
        assert resp.input_tokens == 3
        assert resp.output_tokens == 2
        assert resp.tokens_estimated is False
        meta = backend.get_metadata()
        assert meta["model_type"] == "qwen2"
        assert meta["extra"]["local_files_only"] is True
        backend.unload()


def test_vllm_missing_dependency_and_mocked_batch_generation() -> None:
    backend = VLLMBackend(BackendConfig(backend="vllm", model="tiny-model", device="cpu"))
    real_import = builtins.__import__

    def _no_vllm(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "vllm":
            raise ImportError("No module named 'vllm'")
        return real_import(name, *args, **kwargs)

    with (
        patch.object(builtins, "__import__", side_effect=_no_vllm),
        pytest.raises(DependencyError, match='pip install "inferbench\\[vllm\\]"'),
    ):
        backend.load()

    class _FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def generate(self, prompts: list[str], params: Any) -> list[Any]:
            return [
                types.SimpleNamespace(
                    prompt_token_ids=[1, 2, 3, 4],
                    outputs=[
                        types.SimpleNamespace(
                            text=f"reply to {p}",
                            token_ids=[10, 11, 12],
                            finish_reason="stop",
                        )
                    ],
                )
                for p in prompts
            ]

    fake_vllm = types.SimpleNamespace(LLM=_FakeLLM, SamplingParams=_FakeSamplingParams)
    with patch.dict(sys.modules, {"vllm": fake_vllm}):
        b = VLLMBackend(BackendConfig(backend="vllm", model="meta-llama/Llama-3-8B", device="cpu"))
        b.load()
        resps = b.generate_batch(["p1", "p2"])
        assert len(resps) == 2
        assert resps[0].input_tokens == 4
        assert resps[0].output_tokens == 3
        assert resps[0].text == "reply to p1"
        assert b.get_metadata()["backend"] == "vllm"
        b.unload()


def test_openai_api_sync_and_errors() -> None:
    call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.headers["Authorization"] == "Bearer sk-test-key"
        body = json.loads(request.content.decode("utf-8"))
        if body["messages"][0]["content"] == "rate_limit":
            return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"error": "slow down"})
        if body["messages"][0]["content"] == "bad_json":
            return httpx.Response(200, content=b"{invalid")
        if body["messages"][0]["content"] == "missing_choices":
            return httpx.Response(200, json={"id": "x"})
        if body["messages"][0]["content"] == "timeout":
            raise httpx.ReadTimeout("read timed out", request=request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "model": "gpt-test",
                "choices": [{"message": {"content": "hello world"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2},
            },
        )

    transport = httpx.MockTransport(_handler)
    cfg = BackendConfig(
        backend="openai_api",
        model="gpt-test",
        base_url="https://api.example.com/v1",
        api_key="sk-test-key",  # type: ignore[arg-type]
        max_retries=1,
    )
    backend = OpenAICompatibleBackend(cfg, transport=transport)
    backend.load()

    ok = backend.generate(InferenceRequest(prompt="hi"))
    assert ok.text == "hello world"
    assert ok.input_tokens == 7
    assert ok.output_tokens == 2
    assert ok.tokens_estimated is False
    assert "sk-test-key" not in json.dumps(backend.get_metadata())

    with pytest.raises(RateLimitError) as rl:
        backend.generate(InferenceRequest(prompt="rate_limit"))
    assert rl.value.retry_after == pytest.approx(0.01)

    with pytest.raises(InferenceError, match="Malformed JSON"):
        backend.generate(InferenceRequest(prompt="bad_json"))

    with pytest.raises(InferenceError, match="missing non-empty 'choices'"):
        backend.generate(InferenceRequest(prompt="missing_choices"))

    with pytest.raises(BenchmarkTimeoutError):
        backend.generate(InferenceRequest(prompt="timeout"))

    backend.unload()


async def test_openai_api_async_streaming_ttft_and_itl() -> None:
    sse_payload = (
        b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2}}\n\n'
        b"data: [DONE]\n\n"
    )

    async def _async_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_payload,
        )

    transport = httpx.MockTransport(_async_handler)
    cfg = BackendConfig(
        backend="openai_api",
        model="gpt-stream",
        base_url="http://localhost:8000/v1",
        stream=True,
    )
    backend = OpenAICompatibleBackend(cfg, async_transport=transport)
    backend.load()
    resp = await backend.generate_async(InferenceRequest(prompt="hi", stream=True))
    assert resp.text == "Hello"
    assert resp.ttft_ms is not None and resp.ttft_ms >= 0.0
    assert len(resp.itl_ms) == 1
    assert resp.input_tokens == 4
    assert resp.output_tokens == 2
    assert resp.finish_reason == "stop"
    backend.unload()


def test_openai_api_requires_model() -> None:
    with pytest.raises(ModelLoadError):
        OpenAICompatibleBackend(BackendConfig(backend="openai_api")).load()


async def test_openai_api_streaming_retries_and_aclose() -> None:
    attempts = 0
    sse_ok = (
        b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    )

    async def _retry_stream_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_ok,
        )

    transport = httpx.MockTransport(_retry_stream_handler)
    cfg = BackendConfig(
        backend="openai_api",
        model="gpt-stream",
        base_url="http://localhost:8000/v1",
        stream=True,
        max_retries=2,
    )
    backend = OpenAICompatibleBackend(cfg, async_transport=transport)
    backend.load()
    resp = await backend.generate_async(InferenceRequest(prompt="hi", stream=True))
    assert attempts == 2
    assert resp.text == "OK"
    await backend.aclose()
    assert backend._async_client is None
    backend.unload()


def test_transformers_streaming_timeout_raises_benchmark_timeout() -> None:
    import queue

    class _FakeStreamer:
        def __init__(self, *args: Any, timeout: float | None = None, **kwargs: Any) -> None:
            self.timeout = timeout

        def __iter__(self) -> _FakeStreamer:
            return self

        def __next__(self) -> str:
            raise queue.Empty

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 2

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> _FakeTok:
            return cls()

        def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1, 2]])}

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Linear(2, 2)

        @property
        def device(self) -> torch.device:
            return torch.device("cpu")

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> _FakeModel:
            return cls()

        def generate(self, **kwargs: Any) -> None:
            return None

    fake_tf = types.SimpleNamespace(
        AutoTokenizer=_FakeTok,
        AutoModelForCausalLM=_FakeModel,
        TextIteratorStreamer=_FakeStreamer,
    )
    with patch.dict(sys.modules, {"transformers": fake_tf}):
        cfg = BackendConfig(
            backend="transformers",
            model="local/m",
            device="cpu",
            timeout_seconds=0.05,
        )
        backend = TransformersBackend(cfg)
        backend.load()
        with pytest.raises(BenchmarkTimeoutError, match="timed out"):
            backend.generate(InferenceRequest(prompt="hi", stream=True))
        backend.unload()


def test_transformers_streaming_success_and_vllm_missing_model() -> None:
    class _OkStreamer:
        def __init__(self, *args: Any, timeout: float | None = None, **kwargs: Any) -> None:
            self.pieces = iter(["Hello", " world"])

        def __iter__(self) -> _OkStreamer:
            return self

        def __next__(self) -> str:
            return next(self.pieces)

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 2

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> _FakeTok:
            return cls()

        def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1, 2]])}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10, 11]

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Linear(2, 2)

        @property
        def device(self) -> torch.device:
            return torch.device("cpu")

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> _FakeModel:
            return cls()

        def generate(self, **kwargs: Any) -> None:
            return None

    fake_tf = types.SimpleNamespace(
        AutoTokenizer=_FakeTok,
        AutoModelForCausalLM=_FakeModel,
        TextIteratorStreamer=_OkStreamer,
    )
    with patch.dict(sys.modules, {"transformers": fake_tf}):
        cfg = BackendConfig(backend="transformers", model="local/m", device="cpu", stream=True)
        backend = TransformersBackend(cfg)
        backend.load()
        resp = backend.generate(InferenceRequest(prompt="hi", stream=True))
        assert resp.text == "Hello world"
        assert resp.ttft_ms is not None
        assert len(resp.itl_ms) == 1
        assert resp.output_tokens == 2
        backend.unload()

    with pytest.raises(ModelLoadError):
        VLLMBackend(BackendConfig(backend="vllm")).load()


def test_openai_api_sync_stream_and_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_OPENAI_TOKEN", "sk-env-12345678")
    sse_ok = (
        b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}\n\n'
        b"data: [DONE]\n\n"
    )

    def _sync_stream(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-env-12345678"
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse_ok)

    cfg = BackendConfig(
        backend="openai_api",
        model="gpt-sync-stream",
        base_url="https://api.example.com/v1",
        api_key_env="TEST_OPENAI_TOKEN",
        stream=True,
    )
    backend = OpenAICompatibleBackend(cfg, transport=httpx.MockTransport(_sync_stream))
    backend.load()
    resp = backend.generate(InferenceRequest(prompt="hi", stream=True))
    assert resp.text == "Hi"
    assert resp.ttft_ms is not None
    assert resp.input_tokens == 3
    assert resp.output_tokens == 1
    backend.unload()
