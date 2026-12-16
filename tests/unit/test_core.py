"""Unit tests for inferbench.core modules."""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError as PydanticValidationError

from inferbench.core.config import (
    BackendConfig,
    BenchmarkConfig,
    PrecisionType,
    TorchTraceConfig,
    redact_mapping,
)
from inferbench.core.exceptions import (
    DependencyError,
    InferBenchError,
    RateLimitError,
    RegistryError,
)
from inferbench.core.interfaces import InferenceRequest, InferenceResponse
from inferbench.core.lifecycle import (
    LifecycleManager,
    SecretRedactingFilter,
    discover_environment,
    get_logger,
    redact_text,
    resolve_device,
    set_deterministic_seed,
)
from inferbench.core.registry import Registry


def test_dependency_error_message_with_extra() -> None:
    err = DependencyError("transformers", extra="transformers", feature="Transformers backend")
    assert isinstance(err, InferBenchError)
    assert 'pip install "inferbench[transformers]"' in str(err)
    assert "Transformers backend" in str(err)


def test_dependency_error_message_without_extra() -> None:
    err = DependencyError("pynvml")
    assert "pip install pynvml" in str(err)


def test_rate_limit_error_retry_after() -> None:
    err = RateLimitError("Too many requests", retry_after=2.5)
    assert err.retry_after == 2.5


def test_benchmark_config_validation_and_redaction() -> None:
    cfg = BenchmarkConfig(
        backend="openai_api",
        model="gpt-4o-mini",
        precision="float16",  # type: ignore[arg-type]
        api_key="sk-test-secret-123456",  # type: ignore[arg-type]
        extra={"custom_token": "abc", "temperature_override": 0.1},
    )
    assert cfg.precision == PrecisionType.FP16
    safe = cfg.to_safe_dict()
    assert safe["api_key"] == "***REDACTED***"
    assert safe["extra"]["custom_token"] == "***REDACTED***"
    assert safe["extra"]["temperature_override"] == 0.1
    assert "sk-test-secret-123456" not in str(safe)


def test_backend_config_local_files_default() -> None:
    cfg = BackendConfig(backend="transformers", model="org/model")
    assert cfg.allow_download is False
    assert cfg.effective_local_files_only() is True

    cfg_allow = BackendConfig(backend="transformers", model="org/model", allow_download=True)
    assert cfg_allow.effective_local_files_only() is False


def test_benchmark_config_rejects_invalid_values() -> None:
    with pytest.raises(PydanticValidationError):
        BenchmarkConfig(concurrency=0)
    with pytest.raises(PydanticValidationError):
        BenchmarkConfig(measurement_iterations=0)
    with pytest.raises(PydanticValidationError):
        TorchTraceConfig(activities=[])  # type: ignore[arg-type]


def test_redact_mapping_nested() -> None:
    data = {"headers": {"Authorization": "Bearer xyz"}, "name": "ok"}
    redacted = redact_mapping(data)
    assert redacted["headers"]["Authorization"] == "***REDACTED***"
    assert redacted["name"] == "ok"


def test_secret_redacting_filter() -> None:
    flt = SecretRedactingFilter()
    record = logging.LogRecord(
        name="inferbench",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Using key sk-abcdef12345678 and Bearer secret_tok",
        args=(),
        exc_info=None,
    )
    flt.filter(record)
    assert "sk-abcdef12345678" not in record.msg
    assert "Bearer secret_tok" not in record.msg
    assert "***REDACTED***" in redact_text("api_key=supersecret")


def test_registry_register_resolve_and_errors() -> None:
    reg: Registry[str] = Registry("widget")
    reg.register("Alpha", lambda: "alpha-instance")
    assert "alpha" in reg
    assert reg.list() == ["alpha"]
    assert reg.create("ALPHA") == "alpha-instance"

    with pytest.raises(RegistryError):
        reg.register("alpha", lambda: "dup")
    with pytest.raises(RegistryError):
        reg.get("missing")


def test_lifecycle_manager_executes_callbacks_lifo() -> None:
    order: list[str] = []
    with LifecycleManager() as lm:
        lm.register_callback(order.append, "first")
        lm.register_callback(order.append, "second")
    assert order == ["second", "first"]


def test_discover_environment_and_resolve_device() -> None:
    env = discover_environment()
    assert "library_version" in env
    assert "python_version" in env
    assert isinstance(env["cpu_count_logical"], int)
    dev = resolve_device("auto")
    assert dev in {"cpu", "cuda", "mps"}
    assert resolve_device("cpu") == "cpu"


def test_inference_request_response_defaults() -> None:
    req = InferenceRequest(prompt="hello")
    assert req.request_id
    resp = InferenceResponse(request_id=req.request_id, text="world")
    assert resp.input_tokens is None
    assert resp.output_tokens is None
    assert resp.tokens_estimated is False


def test_resolve_api_key_from_env_and_seed_and_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTOM_TEST_KEY", "sk-env-99999999")
    cfg = BackendConfig(backend="openai_api", api_key_env="CUSTOM_TEST_KEY")
    assert cfg.resolve_api_key() == "sk-env-99999999"

    t_cfg = TorchTraceConfig(activities=["CPU", "cpu", "CUDA"])  # type: ignore[list-item]
    assert t_cfg.activities == ["cpu", "cuda"]

    set_deterministic_seed(123)
    log = get_logger("inferbench.test", level=logging.DEBUG)
    assert log.level == logging.DEBUG
