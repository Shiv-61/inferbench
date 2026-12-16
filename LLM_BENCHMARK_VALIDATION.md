# LLM Inference Benchmarking Validation

**Date:** 2026-12-16  
**Environment:** Linux x86_64, Python 3.12.3, PyTorch `2.13.0+cu130` (`cuda: False`), Transformers `5.14.1`, CPU-only host (`vllm` not installed).

---

## 1. Tested Configurations & Scope

| Integration | Test Mode | Model / Endpoint | Offline / Consent Guard |
| --- | --- | --- | --- |
| **Hugging Face Transformers** (`transformers`) | Real local `AutoTokenizer` + `AutoModelForCausalLM` on CPU | Local `tiny-gpt2` (`GPT2LMHeadModel`, 2 layers, `n_embd=64`, paired with cached `gpt2` tokenizer) | `allow_download=False` (`local_files_only=True` enforced) |
| **OpenAI-Compatible HTTP** (`openai_api`) | Real local `HTTPServer` SSE streaming & `httpx.MockTransport` | `local-llm` / `gpt-mock` at `127.0.0.1` | Secret redaction verified |
| **vLLM** (`vllm`) | Mocked `vllm.LLM` + `SamplingParams` & missing-dependency guard | Mocked | Lazy import verified; **not run on live GPU** |

Note: Larger remote models such as `Qwen/Qwen2.5-0.5B-Instruct` were not downloaded automatically because `allow_download=False` is enforced by default and no GPU is present on this host.

---

## 2. Actual Measurements

### A. Real Local Transformers Streaming Benchmark (`examples/llm_transformers_benchmark.py`)
Configuration: `backend="transformers"`, `device="cpu"`, `precision="fp32"`, `batch_size=1`, `concurrency=1`, `warmup_iterations=1`, `measurement_iterations=4`, `max_tokens=16`, `stream=True`.

- **Throughput:** `completed=4`, `failed=0`, `wall_time=0.3013s`, `rps=13.28`
- **E2E Latency:** `mean=75.250ms`, `p50=81.593ms`, `p95=89.789ms`, `p99=90.874ms` (`min=46.670ms`, `max=91.145ms`)
- **TTFT (measured):** `mean=9.811ms`, `p95=11.079ms`
- **TPOT (measured):** `mean=4.028ms`, `p95=4.952ms`
- **Tokens:** `input=26`, `output=68`, `out_tok/s=225.71`, `token_sources=['measured']`, `any_estimated=False`
- **Memory:** `process_rss=925.68MB`, `peak_process_rss=925.75MB`

### B. Concurrency Sweep: Levels 1, 5, 10 (`examples/llm_concurrency_and_comparison.py`)
Configuration: `backend="openai_api"`, `model="local-llm"`, local streaming `HTTPServer`, `warmup_iterations=1`, `measurement_iterations=10`, `max_tokens=16`, `stream=True`.

| Concurrency | Completed / Failed | Mean Latency (ms) | P95 Latency (ms) | Mean TTFT (ms) | RPS | Peak RSS (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| **1** | `10 / 0` | `42.35` | `78.13` | `23.49` | `23.57` | `537.70` |
| **5** | `10 / 0` | `138.40` | `169.86` | `119.51` | `27.66` | `540.64` |
| **10** | `10 / 0` | `423.92` | `1100.93` | `404.53` | `8.72` | `540.92` |

**Observation:** Increasing concurrency from `5` to `10` reduced throughput from `27.66 req/s` to `8.72 req/s` and increased P95 latency from `169.86 ms` to `1100.93 ms` due to single-threaded server serialization and socket contention—demonstrating that higher concurrency does not monotonically improve throughput.

Comparison artifacts generated:
- `benchmark_results/llm_comparison.json`
- `benchmark_results/llm_comparison.html`

---

## 3. Metric Provenance & Streaming Validation

- **Metric provenance (`token_sources`, `tokens_estimated`, `ttft_estimated`):**
  - `TransformersBackend` and `VLLMBackend` report `token_source="measured"` using exact tokenizer/engine token IDs.
  - `OpenAICompatibleBackend` reports `token_source="provider_reported"` when the server returns a `usage` object, and `None` / `"unavailable"` when omitted.
  - Non-streaming runs leave `ttft_ms=None` rather than fabricating TTFT.
- **Streaming chunk filtering (`test_streaming_ignores_empty_and_metadata_chunks_for_ttft`):**
  - Verified that role-only metadata deltas (`{"delta": {"role": "assistant"}}`), empty strings (`""`), and `content: null` chunks do **not** trigger TTFT; `ttft_ms` (`>= 25.0 ms` past a `30 ms` metadata/empty delay) is recorded only on the first non-empty generated token chunk.
- **Equivalence warnings (`ComparisonResult.equivalence_warnings`):**
  - Comparisons automatically flag mismatched `model`, `device`, `precision`, `max_tokens`, or `temperature` so non-equivalent runs are never presented as apples-to-apples.

---

## 4. Automated Test & Quality Results

- `.venv/bin/ruff check src tests examples`: Passed (`All checks passed!`)
- `.venv/bin/mypy src`: Passed (`Success: no issues found in 56 source files`)
- `.venv/bin/pytest tests/integration/test_llm_benchmarking.py`: **3 passed** in 11.03s

---

## 5. Limitations

1. **CPU-only host:** All real Transformers measurements were collected on CPU with a 2-layer `tiny-gpt2` model rather than a GPU-accelerated 0.5B–7B+ parameter model.
2. **TextIteratorStreamer chunking:** `transformers.TextIteratorStreamer` buffers subword tokens until printable UTF-8 boundaries, so very short outputs on fast models may emit a single decoded chunk (resulting in `itl=None` even when `ttft` and `tpot` are measured).
3. **vLLM live execution:** `VLLMBackend` is verified via mocks and lazy-import checks only, as `vllm` is not installed and no CUDA GPU is available.
