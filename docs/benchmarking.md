# Benchmarking Guide

## Measurement Lifecycle

Every `Benchmark.run()` executes eight deterministic phases:

1. **Environment Discovery**: Records library, Python, OS, CPU, PyTorch, and GPU/CUDA metadata.
2. **Configuration Validation**: Validates `BenchmarkConfig` via Pydantic and sets deterministic seeds when configured.
3. **Backend Initialization**: Loads the configured or dependency-injected backend.
4. **Warm-up**: Runs `warmup_iterations` requests; timings are discarded and excluded from statistics.
5. **Measurement**: Resets CUDA peak memory counters, starts background monitors, and runs `measurement_iterations` requests sequentially or with bounded `asyncio` concurrency.
6. **Metric Aggregation**: Computes E2E/model/queue/TTFT/TPOT/ITL latency percentiles, wall-clock throughput, token rates, and CPU/CUDA memory stats.
7. **Report Generation**: Export via `result.report(format=...)` (`text`, `json`, `csv`, `html`).
8. **Cleanup**: Guarantees `backend.unload()` and monitor teardown via `LifecycleManager`, even on failure or cancellation.

## Concurrency & Failure Isolation

- `concurrency=1` and `execution_mode="sync"` run sequentially.
- `concurrency > 1` or `supports_async=True` (with `execution_mode="auto"`) use `run_concurrent_async` with a bounded `asyncio.Queue`, per-request `timeout_seconds`, and queue-delay measurement.
- Individual request failures or timeouts are recorded in `BenchmarkResult.requests` (`success=False`) and `BenchmarkResult.errors` and counted in `throughput.failed_requests` without distorting successful latency percentiles.

## Comparing Runs

```python
comparison = baseline_result.compare(candidate_result)
print(comparison.format_text())
```

Comparisons report latency, throughput, token throughput, and memory side by side so trade-offs (e.g., higher throughput at higher memory cost) remain explicit.
