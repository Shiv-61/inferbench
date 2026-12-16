"""vLLM inference backend with lazy optional dependency loading."""

from __future__ import annotations

import contextlib
import gc
import time
from collections.abc import Sequence
from typing import Any

import torch

from inferbench.backends.base import AbstractBackend
from inferbench.core.config import BackendConfig, PrecisionType
from inferbench.core.exceptions import DependencyError, InferenceError, ModelLoadError
from inferbench.core.interfaces import InferenceRequest, InferenceResponse
from inferbench.core.lifecycle import get_logger
from inferbench.core.registry import BACKEND_REGISTRY
from inferbench.metrics.gpu import collect_gpu_stats

logger = get_logger("inferbench.backends.vllm")


@BACKEND_REGISTRY.register("vllm")
class VLLMBackend(AbstractBackend):
    """Backend integrating with vLLM's Python LLM engine via lazy imports."""

    name = "vllm"
    supports_async = False
    supports_streaming = False

    def __init__(self, config: BackendConfig) -> None:
        super().__init__(config)
        self._llm: Any = None
        self._sampling_params_cls: Any = None

    def _import_vllm(self) -> Any:
        try:
            import vllm

            return vllm
        except ImportError as exc:
            raise DependencyError(
                "vllm",
                extra="vllm",
                feature="vLLM inference backend",
            ) from exc

    def _map_dtype(self) -> str:
        mapping = {
            PrecisionType.AUTO: "auto",
            PrecisionType.FP32: "float32",
            PrecisionType.FP16: "float16",
            PrecisionType.BF16: "bfloat16",
            PrecisionType.INT8: "auto",
        }
        return mapping.get(self.config.precision, "auto")

    def load(self) -> None:
        if self._loaded:
            return
        if not self.config.model:
            raise ModelLoadError("VLLMBackend requires a 'model' identifier or local path.")

        vllm = self._import_vllm()
        try:
            llm_kwargs: dict[str, Any] = {
                "model": self.config.model,
                "dtype": self._map_dtype(),
                "trust_remote_code": self.config.trust_remote_code,
            }
            if self.config.revision is not None:
                llm_kwargs["revision"] = self.config.revision
            if isinstance(self.config.extra.get("vllm_kwargs"), dict):
                llm_kwargs.update(self.config.extra["vllm_kwargs"])

            self._llm = vllm.LLM(**llm_kwargs)
            self._sampling_params_cls = vllm.SamplingParams
            self._loaded = True
            logger.info("Loaded vLLM engine for model='%s'", self.config.model)
        except DependencyError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Failed to initialize vLLM engine: {exc}") from exc

    def _make_sampling_params(self, request: InferenceRequest) -> Any:
        return self._sampling_params_cls(
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        self.ensure_loaded()
        prompt = request.prompt or ""
        prompts = [prompt] * self.config.batch_size if self.config.batch_size > 1 else [prompt]
        responses = self.generate_batch(prompts, request=request)
        return responses[0]

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        request: InferenceRequest | None = None,
    ) -> list[InferenceResponse]:
        """Execute batched vLLM prompt generation and return per-prompt responses."""
        self.ensure_loaded()
        ref = request or InferenceRequest(prompt=prompts[0] if prompts else "")
        try:
            params = self._make_sampling_params(ref)
            start = time.perf_counter()
            outputs = self._llm.generate(list(prompts), params)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
        except Exception as exc:
            raise InferenceError(f"vLLM generation failed: {exc}") from exc

        results: list[InferenceResponse] = []
        for idx, req_out in enumerate(outputs):
            prompt_ids = getattr(req_out, "prompt_token_ids", None)
            first_completion = req_out.outputs[0] if getattr(req_out, "outputs", None) else None
            text = getattr(first_completion, "text", "") if first_completion else ""
            out_ids = getattr(first_completion, "token_ids", None) if first_completion else None
            finish_reason = (
                getattr(first_completion, "finish_reason", None) if first_completion else None
            )
            results.append(
                InferenceResponse(
                    request_id=ref.request_id if idx == 0 else f"{ref.request_id}-{idx}",
                    text=text,
                    input_tokens=len(prompt_ids) if prompt_ids is not None else None,
                    output_tokens=len(out_ids) if out_ids is not None else None,
                    tokens_estimated=False,
                    token_source="measured"
                    if (prompt_ids is not None or out_ids is not None)
                    else "unavailable",
                    finish_reason=finish_reason,
                    model_latency_ms=elapsed_ms,
                    metadata={"batch_size": len(prompts)},
                )
            )
        return results

    def unload(self) -> None:
        self._llm = None
        self._sampling_params_cls = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()

    def get_metadata(self) -> dict[str, Any]:
        gpu_stats = collect_gpu_stats(use_nvml=True)
        return {
            "backend": self.name,
            "model": self.config.model,
            "device": self.resolved_device,
            "precision": self.config.precision.value,
            "batch_size": self.config.batch_size,
            "supports_async": self.supports_async,
            "supports_streaming": self.supports_streaming,
            "extra": {
                "gpu_memory": [
                    {
                        "device_index": g.device_index,
                        "name": g.name,
                        "memory_used_mb": g.memory_used_mb,
                        "memory_total_mb": g.memory_total_mb,
                    }
                    for g in gpu_stats
                ]
            },
        }
