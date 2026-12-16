# TorchTrace Real Profiling Validation

**Date:** 2026-12-16  
**Environment:** Linux x86_64, Python 3.12.3, PyTorch `2.13.0+cu130` (`torch.cuda.is_available() == False`), CPU-only host.

---

## 1. Validation Checklist

| Requirement | Status | Verification Method |
| --- | --- | --- |
| 1. CPU profiling | Verified | `torch.profiler.ProfilerActivity.CPU` via `examples/torchtrace_cpu_profile.py` & `tests/integration/test_torchtrace_validation.py` |
| 2. Operator-level profiling | Verified | `torch.profiler` `key_averages()` via `OperatorProfiler` (`examples/torchtrace_operator_profile.py`) |
| 3. Module-level forward hooks | Verified | `LayerProfiler` tracking nested & repeated module invocations (`call_count`, `total_duration_ms`, `mean_duration_ms`) |
| 4. Input/output shape recording | Verified | Recorded `[[8, 16]] -> [[8, 32]] -> [[8, 4]]` in `test_torchtrace_full_cpu_validation_and_overhead` |
| 5. CPU memory monitoring | Verified | Process RSS (`664.80 MB` / `668.96 MB`) distinguished from host system memory (`1241.01 / 7621.21 MB`) |
| 6. CUDA profiling when supported | Verified (Fallback + Mock) | Automatically filters CUDA activity on CPU-only hosts; CUDA sync & device fallback verified via mocks (`tests/integration/test_pytorch_cpu_benchmark.py`, `tests/unit/test_metrics.py`). Live CUDA kernels not run (no GPU). |
| 7. CUDA allocated vs reserved memory | Verified (Mock) | `test_torchtrace_cuda_memory_allocated_vs_reserved_mocked` verifies `cuda_allocated_mb` (`128.0 MB`), `cuda_reserved_mb` (`256.0 MB`), and peak counters remain distinct. |
| 8. Chrome trace export | Verified | `profile_output/cpu_profile.trace.json` (334,153 bytes) containing `traceEvents` |
| 9. Cleanup after normal execution | Verified | `Active hooks after: 0` in `examples/torchtrace_cpu_profile.py` and `test_torchtrace_full_cpu_validation_and_overhead` |
| 10. Cleanup on model exception | Verified | `test_torchtrace_cleanup_on_model_exception` verifies zero remaining `_forward_hooks` / `_forward_pre_hooks` after `RuntimeError` |

---

## 2. Instrumentation Overhead Comparison

From executing `examples/torchtrace_cpu_profile.py` (`SmallResidualBlock`, 20 iterations, `batch_size=16`, `dim=64`):

- **Unprofiled wall time:** `1.837 ms`
- **TorchTrace profiled wall time (including `torch.profiler`, forward hooks, and system monitor lifecycle):** `1536.708 ms`
- **Observed overhead delta:** `+1534.871 ms`

This demonstrates that `torch.profiler` session setup/teardown and Python forward-hook instrumentation introduce substantial overhead for microsecond-scale CPU models; unprofiled `Benchmark` runs should always be used for absolute latency/throughput numbers.

---

## 3. Examples Executed & Generated Artifacts

```bash
.venv/bin/python examples/torchtrace_cpu_profile.py
.venv/bin/python examples/torchtrace_operator_profile.py
.venv/bin/python examples/torchtrace_memory_profile.py
```

Generated artifacts in `profile_output/` (gitignored):

- `profile_output/cpu_profile.trace.json` (334,153 bytes — Chrome trace JSON)
- `profile_output/cpu_profile_result.json` (11,664 bytes — structured `ProfileResult`)
- `profile_output/operator_profile_result.json` (11 KB — top operators & bottlenecks; top CPU self hotspot `aten::addmm` at `20.974 ms`, 90.3% of top-operator CPU self time)
- `profile_output/memory_profile_result.json` (11 KB — process RSS vs. system memory breakdown)

---

## 4. Automated Test & Quality Results

- `.venv/bin/ruff check src tests examples`: Passed (`All checks passed!`)
- `.venv/bin/mypy src`: Passed (`Success: no issues found in 56 source files`)
- `.venv/bin/pytest tests/integration/test_torchtrace_validation.py`: **3 passed** in 5.12s
