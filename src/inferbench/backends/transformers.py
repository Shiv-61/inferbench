"""Hugging Face Transformers inference backend with lazy imports and offline support."""

from __future__ import annotations

import contextlib
import gc
import queue
import threading
import time
from typing import Any

import torch

from inferbench.backends.base import (
    AbstractBackend,
    move_to_device,
    resolve_torch_dtype,
    synchronize_if_cuda,
)
from inferbench.core.config import BackendConfig, PrecisionType
from inferbench.core.exceptions import (
    BenchmarkTimeoutError,
    DependencyError,
    InferenceError,
    ModelLoadError,
)
from inferbench.core.interfaces import InferenceRequest, InferenceResponse
from inferbench.core.lifecycle import get_logger
from inferbench.core.registry import BACKEND_REGISTRY

logger = get_logger("inferbench.backends.transformers")


@BACKEND_REGISTRY.register("transformers")
class TransformersBackend(AbstractBackend):
    """Backend for Hugging Face AutoModelForCausalLM and AutoTokenizer workloads."""

    name = "transformers"
    supports_async = False
    supports_streaming = True

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        self._model: Any = None
        self._tokenizer: Any = None
        self._parameter_count: int | None = None

    def _import_transformers(self) -> Any:
        try:
            import transformers

            return transformers
        except ImportError as exc:
            raise DependencyError(
                "transformers",
                extra="transformers",
                feature="Hugging Face Transformers backend",
            ) from exc

    def _resolve_dtype(self) -> Any:
        if self.config.precision == PrecisionType.AUTO:
            return "auto"
        if self.config.precision in {PrecisionType.FP32, PrecisionType.FP16, PrecisionType.BF16}:
            return resolve_torch_dtype(self.config.precision, self.resolved_device)
        return "auto"

    def load(self) -> None:
        """Load tokenizer and model lazily, respecting local_files_only / allow_download."""
        if self._loaded:
            return
        if not self.config.model:
            raise ModelLoadError("TransformersBackend requires 'model' identifier or local path.")

        transformers = self._import_transformers()
        local_only = self.config.effective_local_files_only()
        dtype = self._resolve_dtype()

        if self.resolved_device.startswith("cuda") and not torch.cuda.is_available():
            raise ModelLoadError(
                f"Requested device '{self.resolved_device}' but CUDA is unavailable."
            )

        try:
            tok_kwargs: dict[str, Any] = {
                "local_files_only": local_only,
                "trust_remote_code": self.config.trust_remote_code,
            }
            if self.config.revision is not None:
                tok_kwargs["revision"] = self.config.revision

            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.config.model, **tok_kwargs
            )
            if (
                getattr(self._tokenizer, "pad_token_id", None) is None
                and getattr(self._tokenizer, "eos_token", None) is not None
            ):
                self._tokenizer.pad_token = self._tokenizer.eos_token

            model_kwargs: dict[str, Any] = {
                "local_files_only": local_only,
                "trust_remote_code": self.config.trust_remote_code,
            }
            if self.config.revision is not None:
                model_kwargs["revision"] = self.config.revision
            if dtype != "auto":
                model_kwargs["torch_dtype"] = dtype
            if self.config.device_map is not None:
                model_kwargs["device_map"] = self.config.device_map

            self._model = transformers.AutoModelForCausalLM.from_pretrained(
                self.config.model, **model_kwargs
            )
            if self.config.device_map is None and hasattr(self._model, "to"):
                self._model = self._model.to(self.resolved_device)
            if hasattr(self._model, "eval"):
                self._model.eval()
            if hasattr(self._model, "parameters"):
                self._parameter_count = sum(p.numel() for p in self._model.parameters())

            self._loaded = True
            logger.info(
                "Loaded Transformers model='%s' device=%s local_files_only=%s",
                self.config.model,
                self.resolved_device,
                local_only,
            )
        except DependencyError:
            raise
        except Exception as exc:
            hint = (
                " Set allow_download=True if you intend to download weights from Hugging Face Hub."
                if local_only
                else ""
            )
            raise ModelLoadError(
                f"Failed to load Transformers model '{self.config.model}': {exc}.{hint}"
            ) from exc

    def _target_input_device(self) -> str:
        if hasattr(self._model, "device"):
            return str(self._model.device)
        return self.resolved_device

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Run text generation with exact token accounting and optional streaming timing."""
        self.ensure_loaded()
        transformers = self._import_transformers()

        prompt = request.prompt or ""
        prompts = [prompt] * self.config.batch_size if self.config.batch_size > 1 else [prompt]

        try:
            encoded = self._tokenizer(prompts, return_tensors="pt", padding=True)
            target_dev = self._target_input_device()
            encoded = move_to_device(encoded, target_dev)
            input_seq_len = int(encoded["input_ids"].shape[-1])
            input_tokens = int(encoded["input_ids"].numel())

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": request.max_tokens,
                "do_sample": request.temperature > 0.0,
            }
            if request.temperature > 0.0:
                gen_kwargs["temperature"] = request.temperature
                gen_kwargs["top_p"] = request.top_p
            if isinstance(self.config.extra.get("generation_kwargs"), dict):
                gen_kwargs.update(self.config.extra["generation_kwargs"])

            if (
                request.stream
                and self.config.batch_size == 1
                and hasattr(transformers, "TextIteratorStreamer")
            ):
                return self._generate_streaming(
                    transformers, request, encoded, gen_kwargs, input_tokens
                )

            synchronize_if_cuda(target_dev)
            start = time.perf_counter()
            with torch.inference_mode():
                outputs = self._model.generate(**encoded, **gen_kwargs)
            synchronize_if_cuda(target_dev)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            first_seq = outputs[0]
            generated_ids = (
                first_seq[input_seq_len:] if len(first_seq) > input_seq_len else first_seq
            )
            text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
            output_tokens = int(sum(max(0, len(seq) - input_seq_len) for seq in outputs))

            return InferenceResponse(
                request_id=request.request_id,
                text=text,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                tokens_estimated=False,
                token_source="measured",
                finish_reason="stop",
                model_latency_ms=elapsed_ms,
                metadata={"device": target_dev, "batch_size": self.config.batch_size},
            )
        except (BenchmarkTimeoutError, InferenceError):
            raise
        except Exception as exc:
            raise InferenceError(f"Transformers generation failed: {exc}") from exc

    def _generate_streaming(
        self,
        transformers: Any,
        request: InferenceRequest,
        encoded: dict[str, Any],
        gen_kwargs: dict[str, Any],
        input_tokens: int,
    ) -> InferenceResponse:
        streamer = transformers.TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=self.config.timeout_seconds,
        )
        run_kwargs = dict(encoded)
        run_kwargs.update(gen_kwargs)
        run_kwargs["streamer"] = streamer

        errors: list[Exception] = []

        def _worker() -> None:
            try:
                with torch.inference_mode():
                    self._model.generate(**run_kwargs)
            except Exception as exc:
                errors.append(exc)

        start = time.perf_counter()
        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        chunks: list[str] = []
        ttft_ms: float | None = None
        itl_ms: list[float] = []
        last_chunk_perf: float | None = None

        try:
            for piece in streamer:
                now = time.perf_counter()
                if piece:
                    if ttft_ms is None:
                        ttft_ms = (now - start) * 1000.0
                    elif last_chunk_perf is not None:
                        itl_ms.append((now - last_chunk_perf) * 1000.0)
                    last_chunk_perf = now
                    chunks.append(piece)
        except queue.Empty as exc:
            raise BenchmarkTimeoutError(
                f"Transformers streaming timed out after {self.config.timeout_seconds:.2f}s"
            ) from exc

        thread.join(timeout=self.config.timeout_seconds)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if errors:
            raise errors[0]

        text = "".join(chunks)
        output_tokens = len(self._tokenizer.encode(text, add_special_tokens=False)) if text else 0
        return InferenceResponse(
            request_id=request.request_id,
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokens_estimated=False,
            token_source="measured",
            finish_reason="stop",
            ttft_ms=ttft_ms,
            ttft_estimated=False,
            itl_ms=itl_ms,
            model_latency_ms=elapsed_ms,
            metadata={"device": self._target_input_device(), "stream": True},
        )

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()

    def get_metadata(self) -> dict[str, Any]:
        model_cfg = getattr(self._model, "config", None)
        return {
            "backend": self.name,
            "model": self.config.model,
            "device": self._target_input_device()
            if self._model is not None
            else self.resolved_device,
            "precision": self.config.precision.value,
            "batch_size": self.config.batch_size,
            "supports_async": self.supports_async,
            "supports_streaming": self.supports_streaming,
            "model_type": getattr(model_cfg, "model_type", None),
            "parameter_count": self._parameter_count,
            "extra": {
                "revision": self.config.revision,
                "local_files_only": self.config.effective_local_files_only(),
            },
        }
