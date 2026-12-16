"""PyTorch forward-hook layer profiler with guaranteed hook cleanup."""

from __future__ import annotations

import contextlib
import time
from collections import defaultdict
from typing import Any

import torch
from torch import nn

from inferbench.results.models import LayerStats


def _extract_tensor_shapes(obj: Any, *, max_tensors: int = 8) -> list[list[int]]:
    """Extract shapes of tensors inside nested args/outputs without retaining tensors."""
    shapes: list[list[int]] = []

    def _walk(item: Any) -> None:
        if len(shapes) >= max_tensors:
            return
        if isinstance(item, torch.Tensor):
            shapes.append([int(d) for d in item.shape])
        elif isinstance(item, (tuple, list)):
            for child in item:
                _walk(child)
        elif isinstance(item, dict):
            for child in item.values():
                _walk(child)

    _walk(obj)
    return shapes


class LayerProfiler:
    """Instruments an nn.Module with forward hooks to time nested and repeated invocations.

    Note: Forward-hook instrumentation introduces Python call overhead and should not be
    assumed zero-cost. Hooks are always removed when stop() is called or on exception.
    """

    def __init__(self, model: nn.Module, *, sync_cuda: bool = True) -> None:
        self.model = model
        self.sync_cuda = sync_cuda and bool(torch.cuda.is_available())
        self._handles: list[Any] = []
        self._start_stacks: dict[str, list[float]] = defaultdict(list)
        self._durations: dict[str, list[float]] = defaultdict(list)
        self._types: dict[str, str] = {}
        self._input_shapes: dict[str, list[list[int]]] = {}
        self._output_shapes: dict[str, list[list[int]]] = {}

    def start(self) -> None:
        """Attach pre-forward and post-forward hooks to all named modules."""
        self.remove_hooks()
        self._start_stacks.clear()
        self._durations.clear()
        self._types.clear()
        self._input_shapes.clear()
        self._output_shapes.clear()

        if isinstance(self.model, torch.jit.ScriptModule):
            return

        for name, module in self.model.named_modules():
            mod_name = name or "<root>"
            self._types[mod_name] = type(module).__name__

            def _pre_hook(
                _mod: nn.Module,
                inputs: tuple[Any, ...],
                *,
                _key: str = mod_name,
            ) -> None:
                if self.sync_cuda:
                    torch.cuda.synchronize()
                if _key not in self._input_shapes:
                    self._input_shapes[_key] = _extract_tensor_shapes(inputs)
                self._start_stacks[_key].append(time.perf_counter())

            def _post_hook(
                _mod: nn.Module,
                _inputs: tuple[Any, ...],
                outputs: Any,
                *,
                _key: str = mod_name,
            ) -> None:
                if self.sync_cuda:
                    torch.cuda.synchronize()
                end = time.perf_counter()
                stack = self._start_stacks.get(_key)
                if stack:
                    start = stack.pop()
                    self._durations[_key].append((end - start) * 1000.0)
                if _key not in self._output_shapes:
                    self._output_shapes[_key] = _extract_tensor_shapes(outputs)

            self._handles.append(module.register_forward_pre_hook(_pre_hook))
            self._handles.append(module.register_forward_hook(_post_hook))

    def remove_hooks(self) -> None:
        """Remove all registered forward hooks safely."""
        for handle in self._handles:
            with contextlib.suppress(Exception):
                handle.remove()
        self._handles.clear()

    def stop(self) -> list[LayerStats]:
        """Remove hooks and return collected LayerStats."""
        self.remove_hooks()
        stats: list[LayerStats] = []
        for mod_name, durations in self._durations.items():
            if not durations:
                continue
            total_ms = sum(durations)
            count = len(durations)
            stats.append(
                LayerStats(
                    module_name=mod_name,
                    module_type=self._types.get(mod_name, "Module"),
                    call_count=count,
                    total_duration_ms=total_ms,
                    mean_duration_ms=total_ms / count,
                    max_duration_ms=max(durations),
                    input_shapes=self._input_shapes.get(mod_name, []),
                    output_shapes=self._output_shapes.get(mod_name, []),
                )
            )
        stats.sort(key=lambda s: s.total_duration_ms, reverse=True)
        return stats
