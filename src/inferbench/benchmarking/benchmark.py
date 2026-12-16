"""Public Benchmark class providing the primary InferBench developer API."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from inferbench.benchmarking.runner import BenchmarkRunner
from inferbench.core.config import BenchmarkConfig, ExecutionMode, PrecisionType
from inferbench.core.interfaces import BaseBackend, BaseMonitor
from inferbench.results.models import BenchmarkResult


class Benchmark:
    """High-level interface for configuring and running inference benchmarks.

    Example:
        >>> benchmark = Benchmark(
        ...     backend="pytorch",
        ...     model=my_model,
        ...     warmup_iterations=3,
        ...     measurement_iterations=20,
        ... )
        >>> results = benchmark.run(inputs=[tensor_batch], concurrency=1)
        >>> print(results.report())
    """

    def __init__(
        self,
        backend: str | BaseBackend = "pytorch",
        model: Any = None,
        *,
        device: str = "auto",
        precision: str | PrecisionType = PrecisionType.AUTO,
        batch_size: int = 1,
        concurrency: int = 1,
        warmup_iterations: int = 3,
        measurement_iterations: int = 20,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        timeout_seconds: float = 60.0,
        execution_mode: str | ExecutionMode = ExecutionMode.AUTO,
        seed: int | None = 42,
        stream: bool = False,
        allow_download: bool = False,
        local_files_only: bool | None = None,
        allow_unsafe_load: bool = False,
        revision: str | None = None,
        device_map: str | dict[str, Any] | None = None,
        trust_remote_code: bool = False,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        max_retries: int = 2,
        collect_system_metrics: bool = True,
        monitors: Sequence[BaseMonitor] | None = None,
        config: BenchmarkConfig | None = None,
        **extra: Any,
    ) -> None:
        self._backend_instance: BaseBackend | None = None
        self._model_instance: Any = None
        self._monitors = list(monitors) if monitors is not None else None

        if isinstance(backend, BaseBackend):
            self._backend_instance = backend
            backend_name = backend.name
        else:
            backend_name = backend

        model_name: str | None
        if isinstance(model, str) or model is None:
            model_name = model
        else:
            self._model_instance = model
            model_name = type(model).__name__

        if config is not None:
            self.config = config
        else:
            self.config = BenchmarkConfig(
                backend=backend_name,
                model=model_name,
                device=device,
                precision=precision,  # type: ignore[arg-type]
                batch_size=batch_size,
                concurrency=concurrency,
                warmup_iterations=warmup_iterations,
                measurement_iterations=measurement_iterations,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                timeout_seconds=timeout_seconds,
                execution_mode=execution_mode,  # type: ignore[arg-type]
                seed=seed,
                stream=stream,
                allow_download=allow_download,
                local_files_only=local_files_only,
                allow_unsafe_load=allow_unsafe_load,
                revision=revision,
                device_map=device_map,
                trust_remote_code=trust_remote_code,
                base_url=base_url,
                api_key=api_key,  # type: ignore[arg-type]
                api_key_env=api_key_env,
                max_retries=max_retries,
                collect_system_metrics=collect_system_metrics,
                extra=extra,
            )

    @classmethod
    def from_config(
        cls,
        config: BenchmarkConfig,
        *,
        backend: BaseBackend | None = None,
        model_instance: Any = None,
        monitors: Sequence[BaseMonitor] | None = None,
    ) -> Benchmark:
        """Create a Benchmark directly from a validated BenchmarkConfig."""
        instance = cls(
            backend=backend if backend is not None else config.backend,
            model=model_instance if model_instance is not None else config.model,
            monitors=monitors,
            config=config,
        )
        return instance

    def run(
        self,
        prompts: Sequence[str] | None = None,
        *,
        inputs: Sequence[Any] | None = None,
        concurrency: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stream: bool | None = None,
    ) -> BenchmarkResult:
        """Execute the configured benchmark and return a BenchmarkResult."""
        runner = BenchmarkRunner(
            self.config,
            backend=self._backend_instance,
            model_instance=self._model_instance,
            monitors=self._monitors,
        )
        return runner.run(
            prompts=prompts,
            inputs=inputs,
            concurrency=concurrency,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=stream,
        )

    async def run_async(
        self,
        prompts: Sequence[str] | None = None,
        *,
        inputs: Sequence[Any] | None = None,
        concurrency: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stream: bool | None = None,
    ) -> BenchmarkResult:
        """Asynchronously execute the configured benchmark."""
        runner = BenchmarkRunner(
            self.config,
            backend=self._backend_instance,
            model_instance=self._model_instance,
            monitors=self._monitors,
        )
        return await runner.run_async(
            prompts=prompts,
            inputs=inputs,
            concurrency=concurrency,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=stream,
        )
