# InferBench + TorchTrace Architecture Audit

**Audit Date:** 2026-12-16  
**Audited Version:** `0.1.0`  
**Environment:** Linux x86_64, Python 3.12.3, PyTorch `2.13.0+cu130` (`cuda: False`), CPU-only host without `vllm` or `pynvml` installed.

---

## 1. Architecture Overview

The repository follows a layered `src/inferbench/` layout packaged via Hatchling (`pyproject.toml`):

```
Public API & CLI:  inferbench.Benchmark, inferbench.TorchTrace, inferbench.cli.main
        │
        ├── Benchmarking Engine (benchmarking/): Benchmark, BenchmarkRunner, WorkloadGenerator,
        │     warmup, RequestScheduler / FixedConcurrencyScheduler, sequential & asyncio executors
        ├── Profiling Engine (profiling/): TorchTrace, CPUProfiler, CUDAProfiler,
        │     MemoryProfiler, OperatorProfiler, LayerProfiler, TraceExporter
        ├── Backends (backends/): AbstractBackend, PyTorchBackend, TransformersBackend,
        │     VLLMBackend, OpenAICompatibleBackend
        ├── Reporting & Monitoring (reporting/, monitoring/): Text/JSON/CSV/HTML reporters,
        │     SystemMonitor, ProcessMonitor, GPUMonitor, PrometheusExporter
        ├── Metrics & Results (metrics/, results/): latency, throughput, tokens, memory, gpu,
        │     aggregation, typed Pydantic result models, ResultCollector, storage, comparison
        └── Core (core/): Pydantic configs, exceptions, interfaces, registries, lifecycle
```

### Architectural Verification Results
- **Independent usability:** `Benchmark` and `TorchTrace` operate independently without requiring each other at runtime.
- **Shared abstractions:** Both consume `core.config`, `core.exceptions`, `core.lifecycle`, `metrics.memory`, `metrics.gpu`, and `results.models` (`EnvironmentMetadata`, `MemoryMetrics`, `GPUStats`).
- **Import graph:** All 56 Python modules under `src/inferbench/` import cleanly in sequence with zero circular `ImportError` failures. Internal cycles between `results` and `metrics`/`reporting` are avoided via function-scoped imports in `src/inferbench/results/collector.py` and `src/inferbench/results/models.py`.
- **No placeholders/fabrications:** Zero `TODO`/`FIXME`/`XXX` markers, zero bare `except:`, zero fabricated token counts or randomized benchmark metrics. The single `NotImplementedError` is the intentional abstract method default on `BaseBackend.generate_async` (`src/inferbench/core/interfaces.py:75`).

---

## 2. Implemented Features

| Area | Verified Working Components | Notes |
| --- | --- | --- |
| **Core** | `BenchmarkConfig`, `BackendConfig`, `TorchTraceConfig`, `SecretStr` redaction, `SecretRedactingFilter`, `Registry`, `LifecycleManager`, `discover_environment` | Validated by `tests/unit/test_core.py` (12 tests). |
| **Metrics & Results** | Percentile latencies (`p50`/`p90`/`p95`/`p99`, mean/median/min/max/std), wall-clock throughput, non-fabricated token accounting, TTFT/TPOT/ITL aggregation, process RSS vs. system memory, JSON storage, pairwise comparison | Validated by `tests/unit/test_metrics.py` (10 tests) and `tests/unit/test_results.py` (3 tests). |
| **PyTorch Backend** | `torch.inference_mode()`, `model.eval()`, `GenericCallableAdapter`, `TextGenerationAdapter`, TorchScript file loading, shape inference for `nn.Linear` and scripted linear weights, safe `unload()` | Validated on CPU by `tests/unit/test_pytorch_backend.py` and `tests/integration/test_pytorch_e2e.py`. |
| **Benchmark Runner** | 8-phase lifecycle, warm-up exclusion, sequential & bounded-queue `asyncio` concurrency, per-request timeout & error isolation, queue delay tracking | Validated by `tests/unit/test_benchmark_runner.py` (4 tests). |
| **Reporting** | Text, JSON, CSV, and self-contained HTML reports (with HTML escaping) | Validated by `tests/unit/test_reporting.py` (2 tests). |
| **TorchTrace** | `torch.profiler` CPU activity, operator extraction (`OperatorStats`), bottleneck heuristics, forward-hook `LayerProfiler` with exception-safe cleanup, Chrome trace export | Validated on CPU by `tests/unit/test_torchtrace.py` (3 tests) and `tests/performance/test_overhead.py`. |
| **Monitoring & Prometheus** | `SystemMonitor`, `ProcessMonitor`, `GPUMonitor` (CPU fallback), `PrometheusExporter` with bounded labels and no auto-started HTTP server | Validated by `tests/unit/test_monitoring.py` and `tests/unit/test_prometheus.py`. |
| **CLI** | `inferbench benchmark`, `inferbench profile`, `inferbench compare`, `inferbench version` | Validated by `tests/unit/test_cli.py` (3 tests). |
| **Optional Backends (Mocked)** | Lazy imports and missing-dependency `DependencyError` messages for `transformers` and `vllm`; `httpx.MockTransport` sync/async/SSE streaming/rate-limit/timeout tests for `openai_api` | Tested via mocks only (`tests/unit/test_backends_optional.py`); **live external services and real GPU models are untested**. |

---

## 3. Missing Features

1. **Multi-run `BenchmarkResult.compare(...)` ergonomics (`src/inferbench/results/models.py:313`):**  
   While `BenchmarkComparison` (`src/inferbench/benchmarking/comparison.py`) supports 2+ runs, `BenchmarkResult.compare(self, other)` accepts only a single `BenchmarkResult`, whereas the specification calls for comparing two or more benchmark runs via `results.compare(...)`.
2. **Active GPU polling during benchmark runs (`src/inferbench/benchmarking/runner.py:100-112`):**  
   `BenchmarkRunner._build_default_monitors()` attaches `SystemMonitor` only; `GPUMonitor` is not automatically attached during CUDA benchmark runs (GPU metrics are only captured as a single post-run snapshot).
3. **Open-loop / rate-based workload scheduler (`src/inferbench/benchmarking/scheduler.py`):**  
   Only `FixedConcurrencyScheduler` (closed-loop) is implemented; `RequestScheduler` is an extensible ABC ready for future rate-based schedulers.
4. **Per-request CSV export (`src/inferbench/reporting/csv_report.py`):**  
   `CSVReporter` exports aggregate summary metrics (single row) and does not yet offer a per-request CSV table mode.
5. **Real hardware & integration test fixtures (`tests/fixtures/`):**  
   `tests/fixtures/` is empty and no CUDA GPU, live `vllm`, or live `transformers` integration run has been executed on this host.

---

## 4. Broken Functionality & Critical Bugs

1. **[CRITICAL] Runtime parameter overrides in `Benchmark.run()` bypass Pydantic validation (`src/inferbench/benchmarking/runner.py:130-141`):**  
   `BenchmarkRunner.run()` builds `effective_cfg` using `self.config.model_copy(update={...})`. In Pydantic v2, `model_copy()` skips all field and model validators. Verified empirically: `Benchmark(...).run(inputs=[...], concurrency=0)` executed without raising a validation error and emitted `BenchmarkResult(concurrency=0)`. Passing negative `max_tokens` or out-of-range `temperature` similarly bypasses validation.
2. **[CRITICAL] `OpenAICompatibleBackend` cross-loop `AsyncClient` cleanup & streaming retry omission (`src/inferbench/backends/openai_api.py:180-191, 270-281, 405-425`):**  
   - `load()` creates `httpx.AsyncClient` synchronously before `asyncio.run(...)` starts; `BenchmarkRunner._run_async_phase()` runs requests on loop `L1`, closes `L1`, and `unload()` later spawns a new `asyncio.run(self._async_client.aclose())` on loop `L2` (or schedules an unawaited `create_task` when called inside an active loop, which remained pending after `await asyncio.sleep(0)` in verification). Any `RuntimeError: Event loop is closed` during teardown is silently swallowed by `contextlib.suppress(Exception)`, risking leaked sockets on real HTTP connections.
   - When `request.stream=True`, `_generate_stream_sync` and `_generate_stream_async` call `_raise_for_status(resp)` directly without checking `_RETRYABLE_STATUS_CODES` (`429, 500, 502, 503, 504`), silently bypassing `max_retries`.
3. **[HIGH] `TransformersBackend._generate_streaming` lacks streamer timeout (`src/inferbench/backends/transformers.py:209-243`):**  
   `TextIteratorStreamer` is instantiated without `timeout=self.config.timeout_seconds`. If `model.generate()` stalls, `for piece in streamer:` blocks indefinitely before `thread.join(timeout=...)` is ever reached.
4. **[MEDIUM] `Benchmark.run()` rejects positional `prompts` (`src/inferbench/benchmarking/benchmark.py:128`):**  
   `prompts` is keyword-only (`def run(self, *, prompts=None, ...)`), causing `benchmark.run(["..."])` to raise `TypeError`.

---

## 5. Dependency Audit

| Dependency | Classification | Verification Status |
| --- | --- | --- |
| `torch>=2.1.0`, `numpy>=1.24.0`, `pydantic>=2.5.0`, `httpx>=0.26.0`, `psutil>=5.9.0`, `typer>=0.12.0` | Core (Required in `pyproject.toml`) | All 6 are directly imported and used in `src/inferbench/`. |
| `transformers>=4.38.0`, `accelerate>=0.27.0` | Optional (`[transformers]`) | `transformers` is lazy-imported in `TransformersBackend.load()`; `accelerate` is a runtime dependency for `device_map` support in `transformers`, not directly imported. |
| `vllm>=0.4.0` | Optional (`[vllm]`) | Lazy-imported in `VLLMBackend.load()`; excluded from `[all]` intentionally to keep cross-platform installs lightweight. |
| `nvidia-ml-py>=12.535.0` | Optional (`[nvidia]`) | `pynvml` is lazy-imported in `metrics/gpu.py` with graceful fallback to `torch.cuda` / `[]`. |
| `prometheus-client>=0.20.0` | Optional (`[prometheus]` + `[dev]`) | Lazy-imported in `PrometheusExporter.__init__()`. |

### Dependency Findings
- **Core installation without optional deps:** Verified importing `inferbench`, `Benchmark`, and `TorchTrace` with `transformers`, `vllm`, `pynvml`, and `prometheus_client` blocked in `sys.modules`.
- **PyTorch requirement alignment:** `pyproject.toml`, `README.md`, and `docs/installation.md` treat `torch` as a core requirement, and `src/inferbench/__init__.py` eagerly imports `TorchTrace` (which imports `torch` at top level). Note that `core/lifecycle.py`, `metrics/memory.py`, and `metrics/gpu.py` defensively guard `import torch`, which is harmless redundancy rather than an inconsistency.
- **Warning:** In `pyproject.toml`, `prometheus-client` is included in `[dev]`, so test runs in dev environments mask missing `prometheus_client` unless explicitly tested via mocked `ImportError` (which `tests/unit/test_prometheus.py` does).

---

## 6. Security Concerns

1. **[HIGH] Unsafe pickle deserialization via `torch.load(..., weights_only=False)` (`src/inferbench/backends/pytorch.py:263`, `src/inferbench/cli/profile.py:41`):**  
   Loading a non-TorchScript `.pt` file falls back to `torch.load(..., weights_only=False)`, which can execute arbitrary code embedded in untrusted pickle files without requiring an explicit opt-in flag.
2. **API Key & Prompt Redaction (Good, with one minor caveat):**  
   - `BackendConfig` and `BenchmarkConfig` store `api_key` as `SecretStr`, `to_safe_dict()` masks sensitive keys, `SecretRedactingFilter` masks `sk-...`, `Bearer ...`, and `api_key=...` patterns in logs, and `cli/benchmark.py` reads keys from environment variables (`--api-key-env`) rather than CLI arguments.
   - Note: `SecretRedactingFilter` is attached to the `"inferbench"` logger; child loggers propagate to it unless a caller attaches custom handlers directly to child loggers.
3. **HTML Reporting:**  
   `HTMLReporter` escapes all dynamic values via `html.escape(..., quote=True)` (`src/inferbench/reporting/html_report.py`), preventing HTML/XSS injection from model names or error strings.

---

## 7. Technical Debt

1. **Broad `except Exception` / `contextlib.suppress(Exception)` usage:**  
   35 `except Exception` blocks and 14 `contextlib.suppress(Exception)` blocks exist. Most wrap model loading, inference execution, or CUDA/NVML teardown appropriately, but `OpenAICompatibleBackend.unload()` and `TransformersBackend.load()` wrap broad exceptions in ways that can mask underlying diagnostics (e.g., swallowing async loop teardown errors).
2. **Deferred imports for cycle breaking:**  
   `src/inferbench/results/collector.py:55` and `src/inferbench/results/models.py:303,315` defer imports of `metrics`, `reporting`, and `results.comparison` inside methods to avoid circular imports.
3. **Transformers batch decode discrepancy (`src/inferbench/backends/transformers.py:181-183`):**  
   When `batch_size > 1`, `InferenceResponse.text` contains only `outputs[0]` while `output_tokens` sums tokens across the full batch.
4. **Low test coverage on GPU & live optional paths:**  
   Overall branch coverage is 80%, while `metrics/gpu.py` is 28%, `cli/benchmark.py` is 56%, `backends/transformers.py` is 57%, `results/storage.py` is 62%, and `cli/profile.py` is 63%. Live CUDA, `pynvml`, `vllm`, and Hugging Face model execution remain unverified on real hardware.

---

## 8. Prioritized Remediation Plan

1. **P0 — Fix `BenchmarkRunner.run()` Pydantic validation bypass:** Re-validate runtime overrides via `BenchmarkConfig.model_validate(...)` instead of `model_copy(update=...)` so invalid `concurrency`, `max_tokens`, or `temperature` values fail fast with `ValidationError`.
2. **P0 — Fix `OpenAICompatibleBackend` async lifecycle & streaming retries:** Bind `httpx.AsyncClient` to the active event loop, provide `async def aclose()` invoked before the runner's event loop closes, and apply `_RETRYABLE_STATUS_CODES` retry logic consistently in streaming mode.
3. **P1 — Guard `torch.load(..., weights_only=False)` behind explicit opt-in (`allow_unsafe_load=False`):** Require explicit user consent (`allow_unsafe_load=True` / `--allow-unsafe-load`) before deserializing pickled PyTorch modules, while keeping TorchScript (`torch.jit.load`) working seamlessly.
4. **P1 — Fix `TransformersBackend._generate_streaming` timeout:** Pass `timeout=self.config.timeout_seconds` to `TextIteratorStreamer` and convert `queue.Empty` timeouts into `BenchmarkTimeoutError`.
5. **P2 — Ergonomics & observability refinements:** Allow positional `prompts` in `Benchmark.run()`, support 2+ runs in `BenchmarkResult.compare(*others)`, and attach `GPUMonitor` in `BenchmarkRunner._build_default_monitors()` when CUDA is available.
6. **P3 — Hardware CI verification:** Run `pytest -m gpu` and optional `transformers` / `vllm` integration tests in a GPU-enabled environment before tagging `0.1.0`.

---

## 9. Remediations Applied After Audit

The following P0–P2 items from Section 8 were implemented and verified with regression tests:

- **P0 (`BenchmarkRunner.run` validation bypass):** Replaced `model_copy(update=...)` with `BenchmarkConfig.model_validate(...)` in [runner.py](file:///home/shiv-gowda/Code/playground/inferbench/src/inferbench/benchmarking/runner.py) so invalid runtime overrides fail fast.
- **P0 (`OpenAICompatibleBackend` async lifecycle & streaming retries):** Bound `httpx.AsyncClient` to its running event loop, added `aclose()` invoked inside `BenchmarkRunner._run_async_phase`, and enabled `_RETRYABLE_STATUS_CODES` retries in `_generate_stream_sync` and `_generate_stream_async` ([openai_api.py](file:///home/shiv-gowda/Code/playground/inferbench/src/inferbench/backends/openai_api.py)).
- **P1 (`torch.load` unsafe pickle guard):** Added `allow_unsafe_load: bool = False` to `BackendConfig`/`BenchmarkConfig` ([config.py](file:///home/shiv-gowda/Code/playground/inferbench/src/inferbench/core/config.py)), enforced `weights_only=True` by default in [pytorch.py](file:///home/shiv-gowda/Code/playground/inferbench/src/inferbench/backends/pytorch.py) and [profile.py](file:///home/shiv-gowda/Code/playground/inferbench/src/inferbench/cli/profile.py), and added `--allow-unsafe-load` to the CLI.
- **P1 (`TransformersBackend` streaming timeout):** Passed `timeout=self.config.timeout_seconds` to `TextIteratorStreamer` and mapped `queue.Empty` to `BenchmarkTimeoutError` ([transformers.py](file:///home/shiv-gowda/Code/playground/inferbench/src/inferbench/backends/transformers.py)).
- **P2 (API ergonomics & GPU monitor wiring):** Enabled positional `prompts` in `Benchmark.run` / `run_async`, multi-run `BenchmarkResult.compare(other, *others)` in [models.py](file:///home/shiv-gowda/Code/playground/inferbench/src/inferbench/results/models.py), and conditional `GPUMonitor` attachment in `BenchmarkRunner._build_default_monitors` when CUDA is available.

