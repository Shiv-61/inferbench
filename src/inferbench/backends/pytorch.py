"""Native PyTorch inference backend supporting generic models and generation adapters."""

from __future__ import annotations

import contextlib
import gc
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import torch

from inferbench.backends.base import (
    AbstractBackend,
    move_to_device,
    resolve_torch_dtype,
    synchronize_if_cuda,
)
from inferbench.core.config import BackendConfig, PrecisionType
from inferbench.core.exceptions import InferenceError, ModelLoadError
from inferbench.core.interfaces import InferenceRequest, InferenceResponse
from inferbench.core.lifecycle import get_logger
from inferbench.core.registry import BACKEND_REGISTRY

logger = get_logger("inferbench.backends.pytorch")


class PyTorchModelAdapter(ABC):
    """Adapter abstracting how inputs are prepared and outputs interpreted for PyTorch models."""

    @abstractmethod
    def run(
        self,
        model: Any,
        request: InferenceRequest,
        *,
        device: str,
        batch_size: int,
        autocast_dtype: torch.dtype | None,
    ) -> tuple[Any, dict[str, Any]]:
        """Execute model forward/generation and return (output, extra_response_fields)."""


class GenericCallableAdapter(PyTorchModelAdapter):
    """Adapter for standard PyTorch nn.Module or callable tensor models."""

    def __init__(self, default_input_shape: Sequence[int] | None = None) -> None:
        self.default_input_shape = tuple(default_input_shape) if default_input_shape else None

    def _infer_input_tensor(
        self,
        model: Any,
        batch_size: int,
        device: str,
    ) -> torch.Tensor:
        if self.default_input_shape is not None:
            shape = (batch_size, *self.default_input_shape)
            return torch.randn(shape, device=device)

        # Try inferring input feature dimension from first Linear layer or scripted linear weight.
        if isinstance(model, torch.nn.Module):
            for module in model.modules():
                if isinstance(module, torch.nn.Linear):
                    return torch.randn((batch_size, module.in_features), device=device)
            for name, param in model.named_parameters():
                if name.endswith("weight") and param.ndim == 2:
                    return torch.randn((batch_size, int(param.shape[1])), device=device)
        return torch.randn((batch_size, 16), device=device)

    def _prepare_inputs(
        self,
        model: Any,
        request: InferenceRequest,
        *,
        device: str,
        batch_size: int,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        raw = request.inputs
        if raw is None:
            tensor = self._infer_input_tensor(model, batch_size, device)
            return (tensor,), {}

        moved = move_to_device(raw, device)
        if isinstance(moved, dict):
            return (), moved
        if isinstance(moved, tuple):
            return moved, {}
        return (moved,), {}

    def run(
        self,
        model: Any,
        request: InferenceRequest,
        *,
        device: str,
        batch_size: int,
        autocast_dtype: torch.dtype | None,
    ) -> tuple[Any, dict[str, Any]]:
        args, kwargs = self._prepare_inputs(model, request, device=device, batch_size=batch_size)
        amp_device_type = "cuda" if device.startswith("cuda") else "cpu"
        use_autocast = autocast_dtype is not None and (
            amp_device_type == "cuda" or autocast_dtype == torch.bfloat16
        )

        with torch.inference_mode():
            if use_autocast and autocast_dtype is not None:
                with torch.amp.autocast(device_type=amp_device_type, dtype=autocast_dtype):
                    output = model(*args, **kwargs)
            else:
                output = model(*args, **kwargs)

        return output, {"text": "", "finish_reason": "completed"}


class TextGenerationAdapter(PyTorchModelAdapter):
    """Adapter for PyTorch models exposing a HuggingFace-style .generate() + tokenizer."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def run(
        self,
        model: Any,
        request: InferenceRequest,
        *,
        device: str,
        batch_size: int,
        autocast_dtype: torch.dtype | None,
    ) -> tuple[Any, dict[str, Any]]:
        prompt = request.prompt or ""
        prompts = [prompt] * batch_size if batch_size > 1 else [prompt]
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True)
        encoded = move_to_device(encoded, device)
        input_len = int(encoded["input_ids"].shape[-1])
        total_input_tokens = int(encoded["input_ids"].numel())

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": request.max_tokens,
            "do_sample": request.temperature > 0.0,
        }
        if request.temperature > 0.0:
            gen_kwargs["temperature"] = request.temperature
            gen_kwargs["top_p"] = request.top_p

        amp_device_type = "cuda" if device.startswith("cuda") else "cpu"
        use_autocast = autocast_dtype is not None and (
            amp_device_type == "cuda" or autocast_dtype == torch.bfloat16
        )

        with torch.inference_mode():
            if use_autocast and autocast_dtype is not None:
                with torch.amp.autocast(device_type=amp_device_type, dtype=autocast_dtype):
                    outputs = model.generate(**encoded, **gen_kwargs)
            else:
                outputs = model.generate(**encoded, **gen_kwargs)

        first_seq = outputs[0]
        generated_ids = first_seq[input_len:] if len(first_seq) > input_len else first_seq
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        total_output_tokens = int(sum(max(0, len(seq) - input_len) for seq in outputs))

        return outputs, {
            "text": text,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "tokens_estimated": False,
            "finish_reason": "stop",
        }


@BACKEND_REGISTRY.register("pytorch")
class PyTorchBackend(AbstractBackend):
    """Inference backend for native PyTorch models, TorchScript archives, and callables."""

    name = "pytorch"
    supports_async = False
    supports_streaming = False

    def __init__(
        self,
        config: BackendConfig,
        *,
        model: Callable[..., Any] | torch.nn.Module | None = None,
        adapter: PyTorchModelAdapter | None = None,
    ) -> None:
        super().__init__(config)
        self._explicit_model = model or config.extra.get("model_instance")
        self._model: Any = None
        self._parameter_count: int | None = None

        if adapter is not None:
            self._adapter = adapter
        elif "tokenizer" in config.extra:
            self._adapter = TextGenerationAdapter(config.extra["tokenizer"])
        else:
            input_shape = config.extra.get("input_shape")
            self._adapter = GenericCallableAdapter(default_input_shape=input_shape)

        self._autocast_dtype: torch.dtype | None = self._resolve_autocast_dtype()

    def _resolve_autocast_dtype(self) -> torch.dtype | None:
        if self.config.precision == PrecisionType.AUTO:
            return None
        if self.config.precision in {PrecisionType.FP16, PrecisionType.BF16}:
            return cast(
                torch.dtype,
                resolve_torch_dtype(self.config.precision, self.resolved_device),
            )
        return None

    def load(self) -> None:
        """Load the PyTorch model onto the configured device in eval mode."""
        if self._loaded:
            return

        if self.resolved_device.startswith("cuda") and not torch.cuda.is_available():
            raise ModelLoadError(
                f"Requested device '{self.resolved_device}' but CUDA is not available on this host."
            )

        try:
            model_obj = self._load_model_object()
            if isinstance(model_obj, torch.nn.Module):
                model_obj = model_obj.to(self.resolved_device)
                if self.config.precision == PrecisionType.FP32:
                    model_obj = model_obj.float()
                model_obj.eval()
                self._parameter_count = sum(p.numel() for p in model_obj.parameters())
            self._model = model_obj
            self._loaded = True
            logger.info(
                "Loaded PyTorch model on device=%s precision=%s",
                self.resolved_device,
                self.config.precision.value,
            )
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Failed to load PyTorch model: {exc}") from exc

    def _load_model_object(self) -> Any:
        if self._explicit_model is not None:
            return self._explicit_model

        if not self.config.model:
            raise ModelLoadError(
                "PyTorchBackend requires either a model instance or a filesystem path in 'model'."
            )

        path = Path(self.config.model)
        if not path.exists():
            raise ModelLoadError(f"PyTorch model path does not exist: {path}")

        # Try TorchScript first, then standard serialized module/state.
        try:
            return torch.jit.load(str(path), map_location=self.resolved_device)
        except Exception:
            pass

        if self.config.allow_unsafe_load:
            try:
                loaded = torch.load(
                    str(path), map_location=self.resolved_device, weights_only=False
                )
            except Exception as exc:
                raise ModelLoadError(f"Unable to load PyTorch artifact '{path}': {exc}") from exc
        else:
            try:
                loaded = torch.load(str(path), map_location=self.resolved_device, weights_only=True)
            except Exception as exc:
                raise ModelLoadError(
                    f"Unable to safely load PyTorch artifact '{path}' with weights_only=True: {exc}. "
                    "Use a TorchScript archive or pass allow_unsafe_load=True only if you trust the file."
                ) from exc

        if callable(loaded):
            return loaded
        raise ModelLoadError(
            f"Loaded object from '{path}' is type '{type(loaded).__name__}', not a callable "
            "or nn.Module. Save a TorchScript archive or full nn.Module, or pass model= directly."
        )

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        """Execute timed inference on the loaded PyTorch model."""
        self.ensure_loaded()
        try:
            synchronize_if_cuda(self.resolved_device)
            start = time.perf_counter()
            output, fields = self._adapter.run(
                self._model,
                request,
                device=self.resolved_device,
                batch_size=self.config.batch_size,
                autocast_dtype=self._autocast_dtype,
            )
            synchronize_if_cuda(self.resolved_device)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
        except Exception as exc:
            raise InferenceError(f"PyTorch inference failed: {exc}") from exc

        return InferenceResponse(
            request_id=request.request_id,
            text=str(fields.get("text", "")),
            output=output,
            input_tokens=fields.get("input_tokens"),
            output_tokens=fields.get("output_tokens"),
            tokens_estimated=bool(fields.get("tokens_estimated", False)),
            finish_reason=fields.get("finish_reason"),
            model_latency_ms=elapsed_ms,
            metadata={"device": self.resolved_device, "batch_size": self.config.batch_size},
        )

    def unload(self) -> None:
        """Release model references and clear CUDA cache if applicable."""
        self._model = None
        self._loaded = False
        gc.collect()
        if self.resolved_device.startswith("cuda") and torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()

    def get_metadata(self) -> dict[str, Any]:
        model_name = self.config.model
        if model_name is None and self._explicit_model is not None:
            model_name = type(self._explicit_model).__name__
        return {
            "backend": self.name,
            "model": model_name,
            "device": self.resolved_device,
            "precision": self.config.precision.value,
            "batch_size": self.config.batch_size,
            "supports_async": self.supports_async,
            "supports_streaming": self.supports_streaming,
            "model_type": type(self._model).__name__ if self._model is not None else None,
            "parameter_count": self._parameter_count,
        }
