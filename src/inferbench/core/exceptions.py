"""Custom exceptions for InferBench and TorchTrace."""

from __future__ import annotations


class InferBenchError(Exception):
    """Base exception for all InferBench and TorchTrace errors."""


class ConfigurationError(InferBenchError):
    """Raised when configuration is invalid or incomplete."""


class ValidationError(InferBenchError):
    """Raised when runtime input or data validation fails."""


class DependencyError(InferBenchError):
    """Raised when an optional dependency required for a feature is missing."""

    def __init__(
        self,
        package: str,
        *,
        extra: str | None = None,
        feature: str | None = None,
        message: str | None = None,
    ) -> None:
        self.package = package
        self.extra = extra
        self.feature = feature
        if message is None:
            target = f" for {feature}" if feature else ""
            if extra:
                install_cmd = f'pip install "inferbench[{extra}]"'
            else:
                install_cmd = f"pip install {package}"
            message = (
                f"Optional dependency '{package}' is required{target} but is not installed. "
                f"Install it with: {install_cmd}"
            )
        super().__init__(message)


class RegistryError(InferBenchError):
    """Raised when registering or resolving a component fails."""


class BackendError(InferBenchError):
    """Base exception for backend execution errors."""


class ModelLoadError(BackendError):
    """Raised when loading or initializing a model fails."""


class InferenceError(BackendError):
    """Raised when executing model inference fails."""


class BenchmarkTimeoutError(BackendError):
    """Raised when an inference request or benchmark phase exceeds its timeout."""


class RateLimitError(BackendError):
    """Raised when an external API backend reports rate limiting (e.g., HTTP 429)."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        self.retry_after = retry_after
        super().__init__(message)


class ProfilingError(InferBenchError):
    """Raised when TorchTrace profiling encounters an error."""


class ReportingError(InferBenchError):
    """Raised when generating or exporting a report fails."""
