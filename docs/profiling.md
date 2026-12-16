# TorchTrace Profiling Guide

TorchTrace wraps `torch.profiler`, PyTorch forward hooks, memory snapshots, and system monitors behind a standalone API.

## Basic Usage

```python
from inferbench import TorchTrace

profiler = TorchTrace(
    model=model,
    activities=["cpu", "cuda"],
    record_shapes=True,
    profile_memory=True,
    profile_layers=True,
    trace_output_path="trace.json",
)

with profiler:
    output = model(x)

print(profiler.report())
```

## Capabilities

- **CPU & CUDA Activities**: Uses `torch.profiler.ProfilerActivity.CPU` and automatically includes `CUDA` when `torch.cuda.is_available()` is `True`.
- **Operator Profiling**: Collects `OperatorStats` (`cpu_total_us`, `cpu_self_us`, `cuda_total_us`, `cuda_self_us`, `call_count`, memory usage, and input shapes) and highlights top hotspots in `result.bottlenecks`.
- **Layer Profiling**: Attaches forward pre/post hooks to track nested and repeated `nn.Module` invocations without retaining input/output tensor references. Hooks are always removed on exit or exception.
- **Chrome Trace Export**: Call `profiler.export_trace("trace.json")` or pass `trace_output_path` to inspect timelines in `chrome://tracing` or Perfetto UI.

## Caveats

- Forward-hook instrumentation adds Python overhead. Compare against uninstrumented runs when measuring absolute latency.
- TorchScript `ScriptModule` models do not support PyTorch forward hooks; TorchTrace skips layer hooks automatically while still capturing operator and memory profiles.
