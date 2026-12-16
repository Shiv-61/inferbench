"""OpenAI-compatible HTTP API inference backend using httpx."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Sequence
from typing import Any

import httpx

from inferbench.backends.base import AbstractBackend
from inferbench.core.config import BackendConfig
from inferbench.core.exceptions import (
    BenchmarkTimeoutError,
    ConfigurationError,
    InferenceError,
    ModelLoadError,
    RateLimitError,
)
from inferbench.core.interfaces import InferenceRequest, InferenceResponse
from inferbench.core.lifecycle import get_logger
from inferbench.core.registry import BACKEND_REGISTRY

logger = get_logger("inferbench.backends.openai_api")

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class _RetryableStreamError(Exception):
    """Internal signal to retry a streaming HTTP attempt on transient status codes."""

    def __init__(self, retry_delay: float) -> None:
        self.retry_delay = retry_delay
        super().__init__("Retryable streaming HTTP status")


@BACKEND_REGISTRY.register("openai_api")
@BACKEND_REGISTRY.register("openai")
class OpenAICompatibleBackend(AbstractBackend):
    """Async & sync HTTP backend for OpenAI-compatible /chat/completions endpoints."""

    name = "openai_api"
    supports_async = True
    supports_streaming = True

    def __init__(
        self,
        config: BackendConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(config)
        self._sync_transport = transport
        self._async_transport = async_transport
        self._sync_client: httpx.Client | None = None
        self._async_client: httpx.AsyncClient | None = None
        self._async_client_loop: asyncio.AbstractEventLoop | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._base_url = (config.base_url or "https://api.openai.com/v1").rstrip("/")
        self._api_key = config.resolve_api_key()

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        extra_headers = self.config.extra.get("headers")
        if isinstance(extra_headers, dict):
            for k, v in extra_headers.items():
                headers[str(k)] = str(v)
        return headers

    def load(self) -> None:
        if self._loaded:
            return
        if not self.config.model:
            raise ModelLoadError("OpenAICompatibleBackend requires 'model' name.")
        if not self._base_url.startswith(("http://", "https://")):
            raise ConfigurationError(f"Invalid base_url '{self._base_url}'; must be http(s)://")

        limits = httpx.Limits(
            max_connections=max(20, int(self.config.extra.get("max_connections", 100))),
            max_keepalive_connections=max(10, int(self.config.extra.get("max_keepalive", 50))),
        )
        timeout = httpx.Timeout(self.config.timeout_seconds)
        headers = self._build_headers()

        self._sync_client = httpx.Client(
            base_url=self._base_url,
            headers=headers,
            timeout=timeout,
            limits=limits,
            transport=self._sync_transport,
        )
        self._loaded = True
        logger.info(
            "Initialized OpenAI-compatible client base_url=%s model=%s",
            self._base_url,
            self.config.model,
        )

    def _get_async_client(self) -> httpx.AsyncClient:
        """Return an AsyncClient bound to the currently running event loop."""
        running_loop = asyncio.get_running_loop()
        if self._async_client is not None and self._async_client_loop is running_loop:
            return self._async_client

        limits = httpx.Limits(
            max_connections=max(20, int(self.config.extra.get("max_connections", 100))),
            max_keepalive_connections=max(10, int(self.config.extra.get("max_keepalive", 50))),
        )
        self._async_client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=self._build_headers(),
            timeout=httpx.Timeout(self.config.timeout_seconds),
            limits=limits,
            transport=self._async_transport,
        )
        self._async_client_loop = running_loop
        return self._async_client

    async def aclose(self) -> None:
        """Close the async HTTP client on its owning event loop."""
        if self._async_client is not None:
            client = self._async_client
            owner_loop = self._async_client_loop
            self._async_client = None
            self._async_client_loop = None
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if owner_loop is None or running_loop is owner_loop:
                await client.aclose()

    def warmup(self, sample_requests: Sequence[InferenceRequest] | None = None) -> None:
        """Execute warmup requests synchronously."""
        super().warmup(sample_requests)

    def _build_payload(self, request: InferenceRequest) -> dict[str, Any]:
        messages = (
            request.inputs
            if isinstance(request.inputs, list)
            else [{"role": "user", "content": request.prompt or ""}]
        )
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stream": request.stream,
        }
        if request.stream and self.config.extra.get("include_stream_usage", True):
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _retry_delay(self, attempt: int, response: httpx.Response | None = None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                with contextlib.suppress(ValueError):
                    return max(0.0, min(float(retry_after), 30.0))
        return float(min(0.25 * (2**attempt), 8.0))

    def _parse_non_stream_response(
        self,
        request: InferenceRequest,
        data: dict[str, Any],
        elapsed_ms: float,
    ) -> InferenceResponse:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise InferenceError("Malformed OpenAI API response: missing non-empty 'choices'.")
        first = choices[0]
        if not isinstance(first, dict):
            raise InferenceError("Malformed OpenAI API response: invalid choice entry.")

        message = first.get("message") or {}
        text = message.get("content") if isinstance(message, dict) else first.get("text", "")
        text = text or ""

        raw_usage = data.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")

        return InferenceResponse(
            request_id=request.request_id,
            text=str(text),
            input_tokens=int(input_tokens) if isinstance(input_tokens, int) else None,
            output_tokens=int(output_tokens) if isinstance(output_tokens, int) else None,
            tokens_estimated=False,
            token_source="provider_reported"
            if (isinstance(input_tokens, int) or isinstance(output_tokens, int))
            else "unavailable",
            finish_reason=first.get("finish_reason"),
            model_latency_ms=elapsed_ms,
            metadata={"api_id": data.get("id"), "model": data.get("model", self.config.model)},
        )

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        self.ensure_loaded()
        assert self._sync_client is not None
        payload = self._build_payload(request)
        endpoint = str(self.config.extra.get("endpoint", "/chat/completions"))

        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            start = time.perf_counter()
            try:
                if request.stream:
                    return self._generate_stream_sync(
                        endpoint,
                        payload,
                        request,
                        start,
                        can_retry=attempt < self.config.max_retries,
                    )

                resp = self._sync_client.post(endpoint, json=payload)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                if (
                    resp.status_code in _RETRYABLE_STATUS_CODES
                    and attempt < self.config.max_retries
                ):
                    time.sleep(self._retry_delay(attempt, resp))
                    continue
                self._raise_for_status(resp)
                data = resp.json()
                return self._parse_non_stream_response(request, data, elapsed_ms)
            except _RetryableStreamError as retry_sig:
                time.sleep(retry_sig.retry_delay)
                continue
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                last_exc = exc
                if attempt < self.config.max_retries:
                    time.sleep(self._retry_delay(attempt))
                    continue
                if isinstance(exc, httpx.TimeoutException):
                    raise BenchmarkTimeoutError(
                        f"OpenAI-compatible API request timed out: {exc}"
                    ) from exc
                raise InferenceError(f"OpenAI-compatible API connection error: {exc}") from exc
            except (RateLimitError, BenchmarkTimeoutError, InferenceError):
                raise
            except ValueError as exc:
                raise InferenceError(f"Malformed JSON response from API: {exc}") from exc
            except Exception as exc:
                raise InferenceError(f"OpenAI-compatible API request failed: {exc}") from exc

        raise InferenceError(f"OpenAI-compatible API request exhausted retries: {last_exc}")

    def _generate_stream_sync(
        self,
        endpoint: str,
        payload: dict[str, Any],
        request: InferenceRequest,
        start: float,
        *,
        can_retry: bool = False,
    ) -> InferenceResponse:
        assert self._sync_client is not None
        chunks: list[str] = []
        ttft_ms: float | None = None
        itl_ms: list[float] = []
        last_tok_perf: float | None = None
        finish_reason: str | None = None
        input_tokens: int | None = None
        output_tokens: int | None = None

        with self._sync_client.stream("POST", endpoint, json=payload) as resp:
            if can_retry and resp.status_code in _RETRYABLE_STATUS_CODES:
                raise _RetryableStreamError(self._retry_delay(0, resp))
            self._raise_for_status(resp)
            for line in resp.iter_lines():
                event = self._parse_sse_line(line)
                if event is None:
                    continue
                if event == "[DONE]":
                    break
                ttft_ms, last_tok_perf, finish_reason, in_t, out_t = self._consume_stream_event(
                    event, start, ttft_ms, last_tok_perf, itl_ms, chunks, finish_reason
                )
                if in_t is not None:
                    input_tokens = in_t
                if out_t is not None:
                    output_tokens = out_t

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return InferenceResponse(
            request_id=request.request_id,
            text="".join(chunks),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokens_estimated=False,
            token_source="provider_reported"
            if (input_tokens is not None or output_tokens is not None)
            else "unavailable",
            finish_reason=finish_reason,
            ttft_ms=ttft_ms,
            ttft_estimated=False,
            itl_ms=itl_ms,
            model_latency_ms=elapsed_ms,
            metadata={"stream": True, "model": self.config.model},
        )

    async def generate_async(self, request: InferenceRequest) -> InferenceResponse:
        self.ensure_loaded()
        client = self._get_async_client()
        payload = self._build_payload(request)
        endpoint = str(self.config.extra.get("endpoint", "/chat/completions"))

        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            start = time.perf_counter()
            try:
                if request.stream:
                    return await self._generate_stream_async(
                        client,
                        endpoint,
                        payload,
                        request,
                        start,
                        can_retry=attempt < self.config.max_retries,
                    )

                resp = await client.post(endpoint, json=payload)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                if (
                    resp.status_code in _RETRYABLE_STATUS_CODES
                    and attempt < self.config.max_retries
                ):
                    await asyncio.sleep(self._retry_delay(attempt, resp))
                    continue
                self._raise_for_status(resp)
                data = resp.json()
                return self._parse_non_stream_response(request, data, elapsed_ms)
            except _RetryableStreamError as retry_sig:
                await asyncio.sleep(retry_sig.retry_delay)
                continue
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                last_exc = exc
                if attempt < self.config.max_retries:
                    await asyncio.sleep(self._retry_delay(attempt))
                    continue
                if isinstance(exc, httpx.TimeoutException):
                    raise BenchmarkTimeoutError(
                        f"OpenAI-compatible API request timed out: {exc}"
                    ) from exc
                raise InferenceError(f"OpenAI-compatible API connection error: {exc}") from exc
            except (RateLimitError, BenchmarkTimeoutError, InferenceError):
                raise
            except ValueError as exc:
                raise InferenceError(f"Malformed JSON response from API: {exc}") from exc
            except Exception as exc:
                raise InferenceError(f"OpenAI-compatible API request failed: {exc}") from exc

        raise InferenceError(f"OpenAI-compatible API request exhausted retries: {last_exc}")

    async def _generate_stream_async(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        payload: dict[str, Any],
        request: InferenceRequest,
        start: float,
        *,
        can_retry: bool = False,
    ) -> InferenceResponse:
        chunks: list[str] = []
        ttft_ms: float | None = None
        itl_ms: list[float] = []
        last_tok_perf: float | None = None
        finish_reason: str | None = None
        input_tokens: int | None = None
        output_tokens: int | None = None

        async with client.stream("POST", endpoint, json=payload) as resp:
            if can_retry and resp.status_code in _RETRYABLE_STATUS_CODES:
                raise _RetryableStreamError(self._retry_delay(0, resp))
            self._raise_for_status(resp)
            async for line in resp.aiter_lines():
                event = self._parse_sse_line(line)
                if event is None:
                    continue
                if event == "[DONE]":
                    break
                ttft_ms, last_tok_perf, finish_reason, in_t, out_t = self._consume_stream_event(
                    event, start, ttft_ms, last_tok_perf, itl_ms, chunks, finish_reason
                )
                if in_t is not None:
                    input_tokens = in_t
                if out_t is not None:
                    output_tokens = out_t

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return InferenceResponse(
            request_id=request.request_id,
            text="".join(chunks),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokens_estimated=False,
            token_source="provider_reported"
            if (input_tokens is not None or output_tokens is not None)
            else "unavailable",
            finish_reason=finish_reason,
            ttft_ms=ttft_ms,
            ttft_estimated=False,
            itl_ms=itl_ms,
            model_latency_ms=elapsed_ms,
            metadata={"stream": True, "model": self.config.model},
        )

    def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.status_code == 429:
            retry_after: float | None = None
            raw = resp.headers.get("Retry-After")
            if raw:
                with contextlib.suppress(ValueError):
                    retry_after = float(raw)
            raise RateLimitError(
                f"API rate limit exceeded (HTTP 429) from {self._base_url}",
                retry_after=retry_after,
            )
        if resp.status_code >= 400:
            raise InferenceError(
                f"API returned HTTP {resp.status_code} from {self._base_url}: {resp.text[:300]}"
            )

    @staticmethod
    def _parse_sse_line(line: str) -> Any:
        stripped = line.strip()
        if not stripped or not stripped.startswith("data:"):
            return None
        payload = stripped[5:].strip()
        if payload == "[DONE]":
            return "[DONE]"
        try:
            return json.loads(payload)
        except json.JSONDecodeError as exc:
            raise InferenceError(f"Malformed SSE JSON chunk: {exc}") from exc

    @staticmethod
    def _consume_stream_event(
        event: dict[str, Any],
        start: float,
        ttft_ms: float | None,
        last_tok_perf: float | None,
        itl_ms: list[float],
        chunks: list[str],
        finish_reason: str | None,
    ) -> tuple[float | None, float | None, str | None, int | None, int | None]:
        choices = event.get("choices") or []
        if choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta") or {}
            content = delta.get("content") if isinstance(delta, dict) else None
            if content:
                now = time.perf_counter()
                if ttft_ms is None:
                    ttft_ms = (now - start) * 1000.0
                elif last_tok_perf is not None:
                    itl_ms.append((now - last_tok_perf) * 1000.0)
                last_tok_perf = now
                chunks.append(str(content))
            if choices[0].get("finish_reason") is not None:
                finish_reason = str(choices[0]["finish_reason"])

        usage = event.get("usage")
        in_t: int | None = None
        out_t: int | None = None
        if isinstance(usage, dict):
            if isinstance(usage.get("prompt_tokens"), int):
                in_t = usage["prompt_tokens"]
            if isinstance(usage.get("completion_tokens"), int):
                out_t = usage["completion_tokens"]
        return ttft_ms, last_tok_perf, finish_reason, in_t, out_t

    def unload(self) -> None:
        if self._sync_client is not None:
            with contextlib.suppress(Exception):
                self._sync_client.close()
            self._sync_client = None
        if self._async_client is not None:
            client = self._async_client
            owner_loop = self._async_client_loop
            self._async_client = None
            self._async_client_loop = None
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                if owner_loop is None or not owner_loop.is_closed():
                    with contextlib.suppress(Exception):
                        asyncio.run(client.aclose())
            else:
                if owner_loop is None or owner_loop is running_loop:
                    task = running_loop.create_task(client.aclose())
                    self._background_tasks.add(task)
                    task.add_done_callback(self._background_tasks.discard)
        self._loaded = False

    def get_metadata(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "model": self.config.model,
            "device": "remote-http",
            "precision": self.config.precision.value,
            "batch_size": self.config.batch_size,
            "supports_async": self.supports_async,
            "supports_streaming": self.supports_streaming,
            "extra": {"base_url": self._base_url, "stream": self.config.stream},
        }
