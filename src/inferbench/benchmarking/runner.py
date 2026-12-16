"""Benchmark runner orchestrating the full 8-phase measurement lifecycle."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Sequence
from typing import Any

from inferbench.benchmarking.concurrency import run_concurrent_async, run_sequential
from inferbench.benchmarking.scheduler import RequestScheduler
from inferbench.benchmarking.warmup import execute_warmup
from inferbench.benchmarking.workload import WorkloadGenerator
from inferbench.core.config import BenchmarkConfig, ExecutionMode
from inferbench.core.exceptions import ConfigurationError, DependencyError
from inferbench.core.interfaces import BaseBackend, BaseMonitor
from inferbench.core.lifecycle import (
    LifecycleManager,
    get_logger,
    resolve_device,
    set_deterministic_seed,
)
from inferbench.core.registry import BACKEND_REGISTRY
from inferbench.metrics.gpu import collect_gpu_stats
from inferbench.metrics.memory import collect_memory_metrics, reset_cuda_peak_memory_stats
from inferbench.results.collector import ResultCollector
from inferbench.results.models import BenchmarkResult, SystemUtilizationSample

logger = get_logger("inferbench.benchmarking.runner")


def _ensure_builtin_backends_registered() -> None:
    """Import built-in backend modules lazily so their registry decorators run."""
    import inferbench.backends.pytorch  # noqa: F401

    for mod_name in (
        "inferbench.backends.transformers",
        "inferbench.backends.vllm",
        "inferbench.backends.openai_api",
    ):
        with contextlib.suppress(ImportError):
            __import__(mod_name)


def resolve_backend(
    config: BenchmarkConfig,
    *,
    backend_instance: BaseBackend | None = None,
    model_instance: Any = None,
) -> BaseBackend:
    """Instantiate or return an injected backend for the given BenchmarkConfig."""
    if backend_instance is not None:
        return backend_instance

    _ensure_builtin_backends_registered()
    backend_name = config.backend.strip().lower()
    if backend_name not in BACKEND_REGISTRY:
        raise ConfigurationError(
            f"Unsupported backend '{config.backend}'. Available: {', '.join(BACKEND_REGISTRY.list())}"
        )

    backend_cfg = config.to_backend_config()
    if model_instance is not None:
        backend_cfg.extra["model_instance"] = model_instance

    factory = BACKEND_REGISTRY.get(backend_name)
    try:
        created = factory(backend_cfg)
    except DependencyError:
        raise
    return created  # type: ignore[return-value]


class BenchmarkRunner:
    """Executes end-to-end benchmark runs across discovery, warmup, measurement, and cleanup."""

    def __init__(
        self,
        config: BenchmarkConfig,
        *,
        backend: BaseBackend | None = None,
        model_instance: Any = None,
        monitors: Sequence[BaseMonitor] | None = None,
        scheduler: RequestScheduler | None = None,
    ) -> None:
        self.config = config
        self._injected_backend = backend
        self._model_instance = model_instance
        self._monitors = list(monitors) if monitors is not None else []
        self._scheduler = scheduler

    def _build_default_monitors(self) -> list[BaseMonitor]:
        if self._monitors:
            return self._monitors
        if not self.config.collect_system_metrics:
            return []
        monitors: list[BaseMonitor] = []
        try:
            from inferbench.monitoring.system_monitor import SystemMonitor

            monitors.append(SystemMonitor(interval_seconds=self.config.monitor_interval_seconds))
        except ImportError:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                from inferbench.monitoring.gpu_monitor import GPUMonitor

                monitors.append(GPUMonitor(interval_seconds=self.config.monitor_interval_seconds))
        except ImportError:
            pass
        return monitors

    def _should_run_async(self, backend: BaseBackend) -> bool:
        if self.config.execution_mode == ExecutionMode.ASYNC:
            return True
        if self.config.execution_mode == ExecutionMode.SYNC:
            return False
        return self.config.concurrency > 1 or backend.supports_async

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
        """Execute all benchmark phases synchronously and return a BenchmarkResult."""
        raw_fields = {name: getattr(self.config, name) for name in BenchmarkConfig.model_fields}
        for key, value in {
            "concurrency": concurrency,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": stream,
        }.items():
            if value is not None:
                raw_fields[key] = value
        effective_cfg = BenchmarkConfig.model_validate(raw_fields)

        # Phase 1 & 2: Seed + Configuration Validation + Backend Resolution
        set_deterministic_seed(effective_cfg.seed)
        resolved_dev = resolve_device(effective_cfg.device)
        backend = resolve_backend(
            effective_cfg,
            backend_instance=self._injected_backend,
            model_instance=self._model_instance,
        )
        monitors = self._build_default_monitors()

        workload = WorkloadGenerator(effective_cfg)
        warmup_requests = workload.build_requests(
            count=effective_cfg.warmup_iterations,
            prompts=prompts,
            inputs=inputs,
            phase="warmup",
        )
        measurement_requests = workload.build_requests(
            count=effective_cfg.measurement_iterations,
            prompts=prompts,
            inputs=inputs,
            phase="measurement",
        )

        collector = ResultCollector(effective_cfg)
        system_samples: list[SystemUtilizationSample] = []
        peak_rss_mb: float | None = None

        with LifecycleManager() as lifecycle:
            # Phase 3: Backend initialization
            backend.load()
            lifecycle.register_callback(backend.unload)

            # Phase 4: Warm-up (excluded from measurement set)
            execute_warmup(backend, warmup_requests)

            # Reset CUDA peak counters after warmup so warmup peaks don't distort measurement.
            reset_cuda_peak_memory_stats()

            for monitor in monitors:
                monitor.start()
                lifecycle.register_callback(monitor.stop)

            # Phase 5: Measurement
            if self._should_run_async(backend):
                request_results, wall_seconds = self._run_async_phase(
                    backend,
                    measurement_requests,
                    effective_cfg,
                )
            else:
                request_results, wall_seconds = run_sequential(backend, measurement_requests)

            for monitor in monitors:
                monitor.stop()
                snap = monitor.snapshot()
                raw_samples = snap.get("samples", [])
                for sample in raw_samples:
                    if isinstance(sample, SystemUtilizationSample):
                        system_samples.append(sample)
                    elif isinstance(sample, dict):
                        system_samples.append(SystemUtilizationSample(**sample))
                if "peak_rss_mb" in snap and snap["peak_rss_mb"] is not None:
                    val = float(snap["peak_rss_mb"])
                    peak_rss_mb = max(peak_rss_mb, val) if peak_rss_mb is not None else val

            for rr in request_results:
                collector.add_request(rr)

            # Phase 6: Metric aggregation
            memory_metrics = collect_memory_metrics(peak_rss_mb=peak_rss_mb)
            gpu_stats = collect_gpu_stats(use_nvml=True)
            metadata = backend.get_metadata()

            return collector.build(
                wall_time_seconds=wall_seconds,
                backend_metadata=metadata,
                resolved_device=metadata.get("device", resolved_dev),
                memory_metrics=memory_metrics,
                gpu_stats=gpu_stats,
                system_samples=system_samples,
            )

    def _run_async_phase(
        self,
        backend: BaseBackend,
        requests: Sequence[Any],
        cfg: BenchmarkConfig,
    ) -> tuple[list[Any], float]:
        async def _execute_and_close() -> tuple[list[Any], float]:
            try:
                return await run_concurrent_async(
                    backend,
                    requests,
                    concurrency=cfg.concurrency,
                    timeout_seconds=cfg.timeout_seconds,
                    max_queue_size=cfg.max_queue_size,
                    scheduler=self._scheduler,
                )
            finally:
                aclose = getattr(backend, "aclose", None)
                if callable(aclose):
                    await aclose()

        coro = _execute_and_close()
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        # If called inside an active event loop, execute in a dedicated worker thread.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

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
        """Async entry point for callers already running inside an asyncio event loop."""
        return await asyncio.to_thread(
            self.run,
            prompts=prompts,
            inputs=inputs,
            concurrency=concurrency,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=stream,
        )
