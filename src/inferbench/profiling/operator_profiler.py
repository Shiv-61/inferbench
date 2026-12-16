"""Operator-level extraction and bottleneck identification for torch.profiler."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from inferbench.results.models import LayerStats, OperatorStats


def _safe_float(obj: Any, *attrs: str) -> float:
    for attr in attrs:
        val = getattr(obj, attr, None)
        if val is not None:
            return float(val)
    return 0.0


def _safe_int(obj: Any, *attrs: str) -> int:
    for attr in attrs:
        val = getattr(obj, attr, None)
        if val is not None:
            return int(val)
    return 0


def _normalize_shapes(raw_shapes: Any) -> list[list[int]]:
    if not raw_shapes:
        return []
    out: list[list[int]] = []
    for item in raw_shapes:
        if isinstance(item, (list, tuple)) and all(isinstance(dim, int) for dim in item):
            out.append([int(dim) for dim in item])
    return out


class OperatorProfiler:
    """Parses torch.profiler FunctionEventAvg tables into structured OperatorStats."""

    def extract(self, prof: Any, *, top_k: int = 25) -> list[OperatorStats]:
        """Extract top operators sorted by total CPU + CUDA execution time."""
        events = prof.key_averages()
        ops: list[OperatorStats] = []
        for evt in events:
            name = str(getattr(evt, "key", "unknown"))
            cpu_total = _safe_float(evt, "cpu_time_total")
            cpu_self = _safe_float(evt, "self_cpu_time_total")
            cuda_total = _safe_float(evt, "device_time_total", "cuda_time_total")
            cuda_self = _safe_float(evt, "self_device_time_total", "self_cuda_time_total")
            cpu_mem = _safe_int(evt, "cpu_memory_usage")
            cuda_mem = _safe_int(evt, "device_memory_usage", "cuda_memory_usage")
            self_cpu_mem = _safe_int(evt, "self_cpu_memory_usage")
            self_cuda_mem = _safe_int(evt, "self_device_memory_usage", "self_cuda_memory_usage")
            shapes = _normalize_shapes(getattr(evt, "input_shapes", None))

            ops.append(
                OperatorStats(
                    name=name,
                    call_count=int(getattr(evt, "count", 0)),
                    cpu_total_us=cpu_total,
                    cpu_self_us=cpu_self,
                    cuda_total_us=cuda_total,
                    cuda_self_us=cuda_self,
                    cpu_memory_bytes=cpu_mem,
                    cuda_memory_bytes=cuda_mem,
                    self_cpu_memory_bytes=self_cpu_mem,
                    self_cuda_memory_bytes=self_cuda_mem,
                    input_shapes=shapes,
                )
            )

        ops.sort(key=lambda o: o.cuda_total_us + o.cpu_total_us, reverse=True)
        return ops[:top_k]

    def identify_bottlenecks(
        self,
        operators: Sequence[OperatorStats],
        layers: Sequence[LayerStats] = (),
        *,
        top_n: int = 5,
    ) -> list[str]:
        """Generate actionable human-readable bottleneck observations."""
        notes: list[str] = []
        if operators:
            total_cpu_self = sum(o.cpu_self_us for o in operators) or 1.0
            by_cpu_self = sorted(operators, key=lambda o: o.cpu_self_us, reverse=True)
            for op in by_cpu_self[:top_n]:
                if op.cpu_self_us <= 0.0:
                    continue
                pct = (op.cpu_self_us / total_cpu_self) * 100.0
                if pct >= 5.0:
                    notes.append(
                        f"CPU hotspot operator '{op.name}': {op.cpu_self_us / 1000.0:.3f} ms self "
                        f"({pct:.1f}% of top-operator CPU self time, calls={op.call_count})."
                    )

            total_cuda_self = sum(o.cuda_self_us for o in operators)
            if total_cuda_self > 0.0:
                by_cuda = sorted(operators, key=lambda o: o.cuda_self_us, reverse=True)
                for op in by_cuda[:top_n]:
                    if op.cuda_self_us <= 0.0:
                        continue
                    pct = (op.cuda_self_us / total_cuda_self) * 100.0
                    if pct >= 5.0:
                        notes.append(
                            f"CUDA hotspot operator '{op.name}': {op.cuda_self_us / 1000.0:.3f} ms self "
                            f"({pct:.1f}% of top-operator CUDA self time, calls={op.call_count})."
                        )

        if layers:
            # Exclude root module ("") when ranking inner layers if child layers exist.
            non_root = [layer for layer in layers if layer.module_name]
            ranked = sorted(
                non_root or list(layers),
                key=lambda layer: layer.total_duration_ms,
                reverse=True,
            )
            for layer in ranked[: min(3, len(ranked))]:
                notes.append(
                    f"Top layer '{layer.module_name or '<root>'}' ({layer.module_type}): "
                    f"{layer.total_duration_ms:.3f} ms total across {layer.call_count} call(s)."
                )
        return notes
