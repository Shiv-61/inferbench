# Testing and Code Quality Report

**Project:** InferBench + TorchTrace (`0.1.0`)  
**Date:** 2026-12-16  
**Environment:** Linux x86_64, Python 3.12.3, PyTorch `2.13.0+cu130` (`torch.cuda.is_available() == False`), CPU-only host without `vllm` or `pynvml` installed.

---

## 1. Commands Executed

All commands were executed inside `.venv` after the final code and test edits:

```bash
.venv/bin/ruff check src tests examples
.venv/bin/ruff format --check src tests examples
.venv/bin/mypy --no-incremental src
.venv/bin/pytest --cov=inferbench --cov-report=term-missing
```

---

## 2. Test & Quality Summary

| Check / Suite | Result |
| --- | --- |
| **Ruff Lint (`ruff check src tests examples`)** | Passed (`All checks passed!`) |
| **Ruff Format (`ruff format --check src tests examples`)** | Passed (`77 files already formatted`) |
| **Static Type Check (`mypy --no-incremental src`)** | Passed (`Success: no issues found in 56 source files`) |
| **Pytest Suite (`pytest --cov=inferbench`)** | **73 passed**, **0 failed**, **0 skipped** (15.68s) |
| **Branch + Statement Coverage** | **88%** (`2971` statements, `275` missed; `680` branches, `142` partial) |

### Test Breakdown by File
- `tests/unit/test_core.py`: 13 passed (config validation, secret redaction, registries, lifecycle, environment discovery, logging, seeding)
- `tests/unit/test_metrics.py`: 12 passed (latency percentiles, TPOT, wall-clock throughput, non-fabricated token accounting, CPU/system memory, mocked NVML & `torch.cuda` GPU stats)
- `tests/unit/test_results.py`: 4 passed (collector, JSON benchmark/profile storage roundtrips, corrupt/missing file errors, 2-run and 3-run comparisons)
- `tests/unit/test_pytorch_backend.py`: 7 passed (`nn.Module`, TorchScript, `TextGenerationAdapter`, unsafe-pickle rejection vs `allow_unsafe_load=True`, async fallback, dtype/device helpers)
- `tests/unit/test_benchmark_runner.py`: 8 passed (warmup isolation, sequential failure isolation, bounded async concurrency, timeout isolation, cancellation cleanup, `Benchmark.from_config`, `run_async`, runtime override validation)
- `tests/unit/test_reporting.py`: 2 passed (Text, JSON, CSV, HTML escaping & sections, unknown format error)
- `tests/unit/test_torchtrace.py`: 5 passed (CPU profiling, nested/repeated layer hooks, exception hook cleanup, explicit `start()`/`stop()` state errors, CUDA/CPU operator bottleneck detection, Chrome trace export)
- `tests/unit/test_monitoring.py`: 3 passed (`ProcessMonitor`, `SystemMonitor`, `GPUMonitor` sampling, idempotent `start()`, thread termination on `stop()`)
- `tests/unit/test_prometheus.py`: 2 passed (bounded-label metrics recording, missing `prometheus_client` `DependencyError`)
- `tests/unit/test_backends_optional.py`: 10 passed (missing `transformers`/`vllm` `DependencyError`, mocked `transformers` offline/streaming/timeout, mocked `vllm` batch generation, `httpx.MockTransport` sync/async/SSE streaming/retries/rate-limit/timeout/`aclose`)
- `tests/unit/test_cli.py`: 4 passed (`--help`, `version`, `benchmark`, `profile`, `compare`, `--prompts-file`, `--input-shape`, `--json`, unsafe-pickle CLI guard)
- `tests/integration/test_pytorch_e2e.py`: 1 passed (CPU PyTorch end-to-end benchmark, HTML report, comparison)
- `tests/integration/test_cpu_only_env.py`: 1 passed (CPU-only end-to-end `Benchmark` + `TorchTrace` with `transformers`, `vllm`, `pynvml`, and `prometheus_client` blocked)
- `tests/performance/test_overhead.py`: 1 passed (measures baseline vs TorchTrace vs InferBench overhead)

---

## 3. Coverage Summary by Package

- `100%`: `__init__.py`, `backends/__init__.py`, `benchmarking/benchmark.py`, `benchmarking/scheduler.py`, `benchmarking/warmup.py`, `core/interfaces.py`, `metrics/latency.py`, `metrics/aggregation.py`, `monitoring/process_monitor.py`, `monitoring/system_monitor.py`, `profiling/cpu_profiler.py`, `results/storage.py`, `version.py`
- `90%–99%`: `backends/base.py` (94%), `benchmarking/concurrency.py` (98%), `benchmarking/comparison.py` (91%), `benchmarking/workload.py` (94%), `cli/main.py` (94%), `core/exceptions.py` (97%), `core/registry.py` (95%), `metrics/throughput.py` (97%), `metrics/tokens.py` (97%), `monitoring/gpu_monitor.py` (93%), `monitoring/prometheus.py` (95%), `reporting/csv_report.py` (91%), `reporting/html_report.py` (90%), `results/collector.py` (94%), `results/comparison.py` (95%), `results/models.py` (99%)
- `75%–89%`: `backends/openai_api.py` (81%), `backends/pytorch.py` (87%), `backends/transformers.py` (78%), `backends/vllm.py` (81%), `benchmarking/runner.py` (87%), `cli/benchmark.py` (86%), `cli/profile.py` (80%), `core/config.py` (89%), `metrics/gpu.py` (87%), `profiling/cuda_profiler.py` (85%), `profiling/memory_profiler.py` (88%), `profiling/operator_profiler.py` (79%), `profiling/profiler.py` (85%), `profiling/torchtrace.py` (84%), `profiling/trace_exporter.py` (83%), `reporting/json_report.py` (88%), `reporting/reporter.py` (77%)
- `<75%`: `core/lifecycle.py` (68%), `metrics/memory.py` (69%) — primarily CUDA-only branches and OS-specific `darwin` memory branches.

---

## 4. Remaining Issues & Hardware Gaps

1. **No GPU / CUDA Hardware on Test Host:**  
   `torch.cuda.is_available()` is `False` on this machine. No real CUDA kernel profiling, CUDA memory allocation/reservation counters, `GPUMonitor` live CUDA polling, or `vllm` GPU execution was run on real GPU hardware.
2. **Optional Backends Verified via Mocks Only:**  
   `TransformersBackend`, `VLLMBackend`, and `OpenAICompatibleBackend` were tested with mocked modules and `httpx.MockTransport` rather than live model weights or external API endpoints.
3. **PyTorch TorchScript Deprecation Warnings:**  
   PyTorch `2.13.0` emits `FutureWarning` for `torch.jit.script` and `torch.jit.load` in tests that exercise TorchScript serialization.
