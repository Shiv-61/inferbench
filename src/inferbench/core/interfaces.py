"""Core abstract interfaces and request/response abstractions."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class InferenceRequest:
    """Unified inference request passed to any InferBench backend."""

    prompt: str | None = None
    inputs: Any = None
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    stream: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class InferenceResponse:
    """Unified inference response returned by any InferBench backend.

    Token counts are never fabricated: when unavailable, fields remain ``None``.
    When an API or adapter provides an estimate rather than exact tokenizer IDs,
    ``tokens_estimated`` must be set to ``True``.
    """

    request_id: str
    text: str = ""
    output: Any = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    tokens_estimated: bool = False
    token_source: str = "unavailable"
    finish_reason: str | None = None
    ttft_ms: float | None = None
    ttft_estimated: bool = False
    itl_ms: list[float] = field(default_factory=list)
    model_latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseBackend(ABC):
    """Abstract interface implemented by all inference backends."""

    name: str = "base"
    supports_async: bool = False
    supports_streaming: bool = False

    @abstractmethod
    def load(self) -> None:
        """Load model weights, clients, or runtime state."""

    @abstractmethod
    def warmup(self, sample_requests: Sequence[InferenceRequest] | None = None) -> None:
        """Run warm-up inference iterations prior to measurement."""

    @abstractmethod
    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Execute a single synchronous inference request."""

    async def generate_async(self, request: InferenceRequest) -> InferenceResponse:
        """Execute an asynchronous inference request.

        Backends without native async support may override or rely on
        ``asyncio.to_thread`` wrappers provided by ``AbstractBackend``.
        """
        raise NotImplementedError(f"Backend '{self.name}' does not implement generate_async")

    @abstractmethod
    def unload(self) -> None:
        """Release model weights, GPU memory, and open network clients."""

    @abstractmethod
    def get_metadata(self) -> dict[str, Any]:
        """Return non-sensitive metadata describing the loaded model and backend."""


class BaseMonitor(ABC):
    """Abstract interface for background or snapshot resource monitors."""

    @abstractmethod
    def start(self) -> None:
        """Start monitoring."""

    @abstractmethod
    def stop(self) -> None:
        """Stop monitoring cleanly."""

    @abstractmethod
    def snapshot(self) -> dict[str, Any]:
        """Capture an instantaneous measurement snapshot."""


class BaseProfiler(ABC):
    """Abstract interface for profiling engines such as TorchTrace."""

    @abstractmethod
    def start(self) -> None:
        """Begin profiling."""

    @abstractmethod
    def stop(self) -> Any:
        """Stop profiling and return structured results."""


class BaseReporter(ABC):
    """Abstract interface for exporting benchmark results."""

    format_name: str = "base"

    @abstractmethod
    def render(self, result: Any) -> str:
        """Render a BenchmarkResult to a string representation."""

    def write(self, result: Any, output_path: str | Path) -> Path:
        """Write a rendered report to disk safely."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.render(result), encoding="utf-8")
        return path
