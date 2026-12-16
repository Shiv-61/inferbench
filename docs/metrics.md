# Metrics Reference

## Latency Metrics (milliseconds)

All latency summaries report `count`, `mean_ms`, `median_ms`, `min_ms`, `max_ms`, `std_ms` (sample std with `ddof=1` when `count > 1`), `p50_ms`, `p90_ms`, `p95_ms`, and `p99_ms`.

- **End-to-End (`e2e`)**: Total wall time from worker pickup to response completion.
- **Model Execution (`model_execution`)**: Time spent inside the backend's inference call, excluding queueing overhead.
- **Queue Delay (`queue_delay`)**: Time spent waiting in the bounded scheduler queue before worker execution.
- **TTFT (`ttft`)**: Time from request start to receipt of the first generated token (streaming backends only unless explicitly marked `ttft_estimated=True`).
- **TPOT (`tpot`)**: Computed as `(total_latency_ms - ttft_ms) / (output_tokens - 1)` when `ttft_ms` is present and `output_tokens > 1`.
- **ITL (`itl`)**: Inter-token latency intervals between consecutive streamed chunks.

## Throughput Metrics

- **Requests per second (`requests_per_second`)**: `completed_requests / wall_time_seconds` over the measured benchmark interval.
- **Token throughput**: `input_tokens_per_second`, `output_tokens_per_second`, and `total_tokens_per_second` computed over `wall_time_seconds`. Remains `None` if the backend does not report token counts.

## Token Accounting

InferBench never fabricates token counts. Exact tokenizer/provider counts set `tokens_estimated=False`. When a backend reports approximate counts, `tokens_estimated=True` is propagated to `TokenMetrics.any_estimated`.

## Memory & GPU Metrics

- **Process RSS (`process_rss_mb`, `peak_process_rss_mb`)**: Resident Set Size of the Python process (distinct from host `system_memory_total_mb` / `system_memory_available_mb`).
- **CUDA Memory**: Distinguishes `cuda_allocated_mb` (live tensor allocations) from `cuda_reserved_mb` (PyTorch caching allocator footprint), plus their peak values during the measurement phase.
- **GPU Stats**: Collected via `pynvml` when installed, with `torch.cuda` fallback. Sampling-based GPU utilization is approximate and may miss short-lived spikes.
