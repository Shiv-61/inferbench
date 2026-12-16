"""TorchTrace: PyTorch model, operator, memory, and layer profiling engine."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from inferbench.core.config import TorchTraceConfig
from inferbench.core.exceptions import ProfilingError
from inferbench.core.interfaces import BaseProfiler
from inferbench.core.lifecycle import discover_environment, get_logger, utc_now_iso
from inferbench.profiling.cpu_profiler import CPUProfiler
from inferbench.profiling.cuda_profiler import CUDAProfiler
from inferbench.profiling.memory_profiler import MemoryProfiler
from inferbench.profiling.operator_profiler import OperatorProfiler
from inferbench.profiling.profiler import LayerProfiler
from inferbench.profiling.trace_exporter import TraceExporter
from inferbench.results.models import EnvironmentMetadata, ProfileResult

logger = get_logger("inferbench.profiling.torchtrace")


class TorchTrace(BaseProfiler):
    """Independent PyTorch profiling engine powered by torch.profiler and forward hooks.

    Example:
        >>> profiler = TorchTrace(
        ...     model=model,
        ...     activities=["cpu", "cuda"],
        ...     record_shapes=True,
        ...     profile_memory=True,
        ... )
        >>> with profiler:
        ...     output = model(input_tensor)
        >>> print(profiler.report())
    """

    def __init__(
        self,
        model: nn.Module | None = None,
        *,
        activities: Sequence[str] = ("cpu", "cuda"),
        record_shapes: bool = True,
        profile_memory: bool = True,
        with_stack: bool = False,
        with_flops: bool = False,
        profile_layers: bool = True,
        track_system_metrics: bool = True,
        sampling_interval_seconds: float = 0.1,
        top_k_operators: int = 25,
        trace_output_path: str | Path | None = None,
        use_nvml: bool = True,
        config: TorchTraceConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or TorchTraceConfig(
            activities=list(activities),  # type: ignore[arg-type]
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=with_stack,
            with_flops=with_flops,
            profile_layers=profile_layers,
            track_system_metrics=track_system_metrics,
            sampling_interval_seconds=sampling_interval_seconds,
            top_k_operators=top_k_operators,
            trace_output_path=str(trace_output_path) if trace_output_path is not None else None,
            use_nvml=use_nvml,
        )

        self._cpu_profiler = CPUProfiler(
            track_system_metrics=self.config.track_system_metrics,
            sampling_interval_seconds=self.config.sampling_interval_seconds,
        )
        self._cuda_profiler = CUDAProfiler(use_nvml=self.config.use_nvml)
        self._memory_profiler = MemoryProfiler()
        self._operator_profiler = OperatorProfiler()
        self._layer_profiler = (
            LayerProfiler(model) if (model is not None and self.config.profile_layers) else None
        )

        self._torch_prof: Any = None
        self._running = False
        self._result: ProfileResult | None = None

    def _resolve_torch_activities(self) -> tuple[list[Any], list[str], bool]:
        resolved: list[Any] = []
        names: list[str] = []
        cuda_enabled = False
        if "cpu" in self.config.activities:
            resolved.append(torch.profiler.ProfilerActivity.CPU)
            names.append("cpu")
        if "cuda" in self.config.activities:
            if torch.cuda.is_available():
                resolved.append(torch.profiler.ProfilerActivity.CUDA)
                names.append("cuda")
                cuda_enabled = True
            else:
                logger.debug(
                    "CUDA requested in TorchTrace activities, but CUDA is unavailable; using CPU only."
                )
        if not resolved:
            resolved.append(torch.profiler.ProfilerActivity.CPU)
            names.append("cpu")
        return resolved, names, cuda_enabled

    def start(self) -> None:
        """Start torch.profiler, memory tracking, system monitors, and layer hooks."""
        if self._running:
            raise ProfilingError("TorchTrace is already running")

        torch_activities, active_names, cuda_enabled = self._resolve_torch_activities()
        self._active_names = active_names
        self._cuda_enabled = cuda_enabled

        self._cuda_profiler.start()
        self._memory_profiler.start()
        self._cpu_profiler.start()
        if self._layer_profiler is not None:
            self._layer_profiler.start()

        try:
            self._torch_prof = torch.profiler.profile(
                activities=torch_activities,
                record_shapes=self.config.record_shapes,
                profile_memory=self.config.profile_memory,
                with_stack=self.config.with_stack,
                with_flops=self.config.with_flops,
            )
            self._torch_prof.__enter__()
            self._running = True
        except Exception as exc:
            # Ensure hooks and monitors are always cleaned up on start failure.
            if self._layer_profiler is not None:
                self._layer_profiler.remove_hooks()
            with contextlib.suppress(Exception):
                self._cpu_profiler.stop()
            raise ProfilingError(f"Failed to start torch.profiler: {exc}") from exc

    def stop(self) -> ProfileResult:
        """Stop profiling, remove hooks cleanly, aggregate stats, and optionally export trace."""
        if not self._running:
            if self._result is not None:
                return self._result
            raise ProfilingError("TorchTrace is not currently running")

        prof_exit_exc: Exception | None = None
        try:
            if self._torch_prof is not None:
                self._torch_prof.__exit__(None, None, None)
        except Exception as exc:
            prof_exit_exc = exc
        finally:
            self._running = False
            layers = self._layer_profiler.stop() if self._layer_profiler is not None else []
            duration_ms, system_samples = self._cpu_profiler.stop()
            gpu_stats = self._cuda_profiler.stop()
            peak_rss = (
                max((s.process_rss_mb for s in system_samples), default=None)
                if system_samples
                else None
            )
            memory = self._memory_profiler.stop(peak_rss_mb=peak_rss)

        if prof_exit_exc is not None:
            raise ProfilingError(
                f"Failed while stopping torch.profiler: {prof_exit_exc}"
            ) from prof_exit_exc

        operators = self._operator_profiler.extract(
            self._torch_prof, top_k=self.config.top_k_operators
        )
        bottlenecks = self._operator_profiler.identify_bottlenecks(operators, layers)

        trace_path: str | None = None
        if self.config.trace_output_path is not None:
            exported = self.export_trace(self.config.trace_output_path)
            trace_path = str(exported)

        self._result = ProfileResult(
            timestamp=utc_now_iso(),
            duration_ms=duration_ms,
            activities=self._active_names,
            cuda_enabled=self._cuda_enabled,
            environment=EnvironmentMetadata(**discover_environment()),
            memory=memory,
            gpu_stats=gpu_stats,
            operators=operators,
            layers=layers,
            system_samples=system_samples,
            bottlenecks=bottlenecks,
            trace_path=trace_path,
        )
        return self._result

    def export_trace(self, output_path: str | Path) -> Path:
        """Export the recorded torch.profiler Chrome trace JSON."""
        if self._torch_prof is None:
            raise ProfilingError("No torch.profiler session available to export")
        return TraceExporter.export_chrome_trace(self._torch_prof, output_path)

    @property
    def result(self) -> ProfileResult:
        if self._result is None:
            raise ProfilingError("TorchTrace has not completed a profiling session yet")
        return self._result

    def report(
        self,
        format: str = "text",
        output_path: str | Path | None = None,
    ) -> str:
        """Render or save the profiling report as text or json."""
        res = self.result
        fmt = format.strip().lower()
        if fmt == "json":
            rendered = res.to_json(indent=2)
        elif fmt == "text":
            lines = [
                f"TorchTrace Profile Report | duration={res.duration_ms:.3f}ms | activities={res.activities}",
                (
                    f"Memory: rss={res.memory.process_rss_mb:.2f}MB, "
                    f"peak_rss={res.memory.peak_process_rss_mb:.2f}MB"
                    + (
                        f", cuda_alloc={res.memory.cuda_allocated_mb:.2f}MB, "
                        f"cuda_reserved={res.memory.cuda_reserved_mb:.2f}MB"
                        if res.memory.cuda_available
                        else ""
                    )
                ),
                "",
                f"Top Operators (showing up to {min(10, len(res.operators))}):",
                f"{'Operator':<36} {'Calls':>6} {'CPU Tot(ms)':>12} {'CPU Self(ms)':>13} {'CUDA Tot(ms)':>13}",
                "-" * 84,
            ]
            for op in res.operators[:10]:
                lines.append(
                    f"{op.name[:36]:<36} {op.call_count:>6} "
                    f"{op.cpu_total_us / 1000.0:>12.3f} {op.cpu_self_us / 1000.0:>13.3f} "
                    f"{op.cuda_total_us / 1000.0:>13.3f}"
                )
            if res.layers:
                lines.extend(
                    [
                        "",
                        f"Top Layers (showing up to {min(10, len(res.layers))}):",
                        f"{'Layer':<32} {'Type':<16} {'Calls':>6} {'Total(ms)':>10} {'Mean(ms)':>10}",
                        "-" * 78,
                    ]
                )
                for layer in res.layers[:10]:
                    lines.append(
                        f"{layer.module_name[:32]:<32} {layer.module_type[:16]:<16} "
                        f"{layer.call_count:>6} {layer.total_duration_ms:>10.3f} "
                        f"{layer.mean_duration_ms:>10.3f}"
                    )
            if res.bottlenecks:
                lines.append("")
                lines.append("Bottlenecks:")
                for item in res.bottlenecks:
                    lines.append(f"  - {item}")
            rendered = "\n".join(lines)
        else:
            raise ProfilingError(
                f"Unsupported TorchTrace report format '{format}'. Use 'text' or 'json'."
            )

        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(rendered, encoding="utf-8")
        return rendered

    def __enter__(self) -> TorchTrace:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        # Always clean up hooks/profiler even if the profiled block raised an error.
        try:
            self.stop()
        except Exception:
            if self._layer_profiler is not None:
                self._layer_profiler.remove_hooks()
            if exc_type is None:
                raise
