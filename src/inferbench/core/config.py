"""Configuration models and secret redaction utilities for InferBench + TorchTrace."""

from __future__ import annotations

import os
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "auth_token",
        "bearer",
        "password",
        "secret",
        "token",
        "access_token",
    }
)


class PrecisionType(str, Enum):
    """Supported numeric precision modes."""

    AUTO = "auto"
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"


class ExecutionMode(str, Enum):
    """Benchmark execution modes."""

    AUTO = "auto"
    SYNC = "sync"
    ASYNC = "async"


def redact_mapping(data: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow/recursive copy of a mapping with sensitive fields redacted."""
    redacted: dict[str, Any] = {}
    for key, value in data.items():
        lowered = key.lower()
        if any(marker in lowered for marker in SENSITIVE_KEYS):
            redacted[key] = "***REDACTED***" if value is not None else None
        elif isinstance(value, dict):
            redacted[key] = redact_mapping(value)
        elif isinstance(value, SecretStr):
            redacted[key] = "***REDACTED***"
        else:
            redacted[key] = value
    return redacted


class BackendConfig(BaseModel):
    """Configuration for initializing and running an inference backend."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    backend: str = Field(default="pytorch", min_length=1)
    model: str | None = Field(default=None)
    device: str = Field(default="auto", min_length=1)
    precision: PrecisionType = Field(default=PrecisionType.AUTO)
    batch_size: int = Field(default=1, ge=1)
    max_tokens: int = Field(default=128, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    revision: str | None = Field(default=None)
    allow_download: bool = Field(
        default=False,
        description="Explicitly allow downloading remote model weights when not cached locally.",
    )
    local_files_only: bool | None = Field(
        default=None,
        description="Force loading only local files. Defaults to not allow_download.",
    )
    allow_unsafe_load: bool = Field(
        default=False,
        description="Explicitly allow torch.load(..., weights_only=False) for pickled PyTorch files.",
    )
    device_map: str | dict[str, Any] | None = Field(default=None)
    trust_remote_code: bool = Field(default=False)
    base_url: str | None = Field(default=None)
    api_key: SecretStr | None = Field(default=None)
    api_key_env: str = Field(default="OPENAI_API_KEY", min_length=1)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    stream: bool = Field(default=False)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("precision", mode="before")
    @classmethod
    def _normalize_precision(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip().lower()
            aliases = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}
            return aliases.get(normalized, normalized)
        return value

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("device must be a non-empty string")
        return cleaned

    def effective_local_files_only(self) -> bool:
        """Determine whether remote downloads must be prevented."""
        if self.local_files_only is not None:
            return self.local_files_only
        return not self.allow_download

    def resolve_api_key(self) -> str | None:
        """Resolve an API key from explicit config or configured environment variable."""
        if self.api_key is not None:
            secret = self.api_key.get_secret_value().strip()
            return secret or None
        env_val = os.environ.get(self.api_key_env, "").strip()
        return env_val or None

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize configuration with secrets redacted."""
        raw = self.model_dump(mode="json")
        if self.api_key is not None:
            raw["api_key"] = "***REDACTED***"
        return redact_mapping(raw)


class BenchmarkConfig(BaseModel):
    """Top-level configuration for an InferBench benchmark run."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    backend: str = Field(default="pytorch", min_length=1)
    model: str | None = Field(default=None)
    device: str = Field(default="auto", min_length=1)
    precision: PrecisionType = Field(default=PrecisionType.AUTO)
    batch_size: int = Field(default=1, ge=1)
    concurrency: int = Field(default=1, ge=1)
    warmup_iterations: int = Field(default=3, ge=0)
    measurement_iterations: int = Field(default=20, ge=1)
    max_tokens: int = Field(default=128, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    execution_mode: ExecutionMode = Field(default=ExecutionMode.AUTO)
    seed: int | None = Field(default=42)
    stream: bool = Field(default=False)
    allow_download: bool = Field(default=False)
    local_files_only: bool | None = Field(default=None)
    allow_unsafe_load: bool = Field(default=False)
    revision: str | None = Field(default=None)
    device_map: str | dict[str, Any] | None = Field(default=None)
    trust_remote_code: bool = Field(default=False)
    base_url: str | None = Field(default=None)
    api_key: SecretStr | None = Field(default=None)
    api_key_env: str = Field(default="OPENAI_API_KEY", min_length=1)
    max_retries: int = Field(default=2, ge=0, le=10)
    max_queue_size: int = Field(default=1024, ge=1)
    collect_system_metrics: bool = Field(default=True)
    monitor_interval_seconds: float = Field(default=0.25, gt=0.01, le=60.0)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("precision", mode="before")
    @classmethod
    def _normalize_precision(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip().lower()
            aliases = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}
            return aliases.get(normalized, normalized)
        return value

    @model_validator(mode="after")
    def _validate_queue_and_concurrency(self) -> BenchmarkConfig:
        if self.max_queue_size < self.concurrency:
            self.max_queue_size = self.concurrency
        return self

    def to_backend_config(self) -> BackendConfig:
        """Build a BackendConfig matching this benchmark configuration."""
        return BackendConfig(
            backend=self.backend,
            model=self.model,
            device=self.device,
            precision=self.precision,
            batch_size=self.batch_size,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            revision=self.revision,
            allow_download=self.allow_download,
            local_files_only=self.local_files_only,
            allow_unsafe_load=self.allow_unsafe_load,
            device_map=self.device_map,
            trust_remote_code=self.trust_remote_code,
            base_url=self.base_url,
            api_key=self.api_key,
            api_key_env=self.api_key_env,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            stream=self.stream,
            extra=dict(self.extra),
        )

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize configuration with secrets redacted."""
        raw = self.model_dump(mode="json")
        if self.api_key is not None:
            raw["api_key"] = "***REDACTED***"
        return redact_mapping(raw)


def _default_activities() -> list[Literal["cpu", "cuda"]]:
    return ["cpu", "cuda"]


class TorchTraceConfig(BaseModel):
    """Configuration for TorchTrace profiling."""

    model_config = ConfigDict(extra="forbid")

    activities: list[Literal["cpu", "cuda"]] = Field(default_factory=_default_activities)
    record_shapes: bool = Field(default=True)
    profile_memory: bool = Field(default=True)
    with_stack: bool = Field(default=False)
    with_flops: bool = Field(default=False)
    profile_layers: bool = Field(default=True)
    track_system_metrics: bool = Field(default=True)
    sampling_interval_seconds: float = Field(default=0.1, gt=0.005, le=10.0)
    top_k_operators: int = Field(default=25, ge=1, le=500)
    trace_output_path: str | None = Field(default=None)
    use_nvml: bool = Field(default=True)

    @field_validator("activities", mode="before")
    @classmethod
    def _normalize_activities(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple, set)):
            normalized = [str(item).strip().lower() for item in value]
            return list(dict.fromkeys(normalized))
        return value

    @field_validator("activities")
    @classmethod
    def _validate_non_empty(
        cls, value: list[Literal["cpu", "cuda"]]
    ) -> list[Literal["cpu", "cuda"]]:
        if not value:
            raise ValueError("activities must contain at least one activity ('cpu' or 'cuda')")
        return value
