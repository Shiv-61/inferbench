# InferBench + TorchTrace

**InferBench + TorchTrace** is a modular, extensible Python library for benchmarking machine learning and LLM inference workloads (**InferBench**) and profiling PyTorch model execution (**TorchTrace**).

---

## Why InferBench Exists

Inference benchmarking scripts are frequently ad-hoc, mix warm-up iterations into measured percentiles, divide single-request latency instead of measuring wall-clock throughput under concurrency, silently drop errors, or require heavyweight serving frameworks just to evaluate a local model.

InferBench + TorchTrace provides:

- Clean separation between **model initialization**, **warm-up**, **measurement**, **telemetry**, and **reporting**.
- Strictly **optional** backend and GPU monitoring integrations so the core package runs anywhere—including CPU-only CI environments.
- Accurate **wall-clock throughput**, **percentile latency**, **LLM streaming timing (TTFT, TPOT, ITL)**, and **CPU/CUDA memory accounting**.
- Built-in **TorchTrace** profiling powered by `torch.profiler` and safe forward-hook layer instrumentation.

---

## Features

- **InferBench Benchmarking Engine**: sequential and bounded-concurrency `asyncio` execution, warm-up isolation, queueing delay tracking, timeout & failure isolation, and multi-run trade-off comparisons.
- **Multiple Backends**: native `pytorch` (`nn.Module`, TorchScript, callables, generation adapters), `transformers` (offline/local support, `TextIteratorStreamer`), `vllm` (lazy-imported), and `openai_api` (sync/async `httpx` pooling, retries, rate limits, SSE streaming).
- **TorchTrace Profiling Engine**: `torch.profiler` CPU/CUDA operator timing, Chrome trace export, allocated vs. reserved CUDA memory tracking, process vs. system memory distinction, optional NVML GPU stats, and forward-hook layer profiling with guaranteed cleanup.
- **Reporting & Observability**: Text, JSON, CSV, and self-contained HTML reports, plus optional bounded-label Prometheus metrics (`PrometheusExporter`).
- **CLI (`inferbench`)**: `benchmark`, `profile`, `compare`, and `version` subcommands.

---

## Architecture

```
+-------------------------------------------------------------------+
|                        Public API & CLI                           |
|          Benchmark   |   TorchTrace   |   inferbench CLI          |
+-------------------------------------------------------------------+
          |                      |                       |
          v                      v                       v
+-------------------+  +-------------------+  +---------------------+
| Benchmarking      |  | Profiling         |  | Reporting           |
| Runner, Warmup,   |  | TorchTrace, Ops,  |  | JSON, CSV, HTML,    |
| Scheduler, Async  |  | Layers, Memory    |  | Text, Comparison    |
+-------------------+  +-------------------+  +---------------------+
          |                      |                       |
          v                      v                       v
+-------------------+  +-------------------+  +---------------------+
| Backends          |  | Metrics & Results |  | Monitoring          |
| PyTorch, HF,      |  | Latency, Tokens,  |  | System, Process,    |
| vLLM, OpenAI API  |  | Throughput, GPU   |  | GPU, Prometheus     |
+-------------------+  +-------------------+  +---------------------+
          \                      |                      /
           v                     v                     v
+-------------------------------------------------------------------+
| Core: Config (Pydantic), Exceptions, Interfaces, Registry, Log    |
+-------------------------------------------------------------------+
```

---

## Installation

Install the core package (works without `transformers`, `vllm`, `nvidia-ml-py`, or `prometheus-client`):

```bash
pip install inferbench
```

For local development from source:

```bash
pip install -e ".[dev]"
```

### Optional Dependencies

```bash
# Hugging Face Transformers backend
pip install "inferbench[transformers]"

# vLLM backend
pip install "inferbench[vllm]"

# NVIDIA NVML GPU telemetry
pip install "inferbench[nvidia]"

# Prometheus metrics exporter
pip install "inferbench[prometheus]"
```

See [docs/installation.md](docs/installation.md) for details.

---

## Quick Start

### Benchmarking a PyTorch Model

```python
import torch
from torch import nn
from inferbench import Benchmark

model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16))
inputs = [torch.randn(4, 32)]

benchmark = Benchmark(
    backend="pytorch",
    model=model,
    device="auto",
    warmup_iterations=3,
    measurement_iterations=20,
)

results = benchmark.run(inputs=inputs)
print(results.report())
```

### Benchmarking an LLM Backend

```python
from inferbench import Benchmark

benchmark = Benchmark(
    backend="transformers",
    model="Qwen/Qwen2.5-0.5B-Instruct",
    warmup_iterations=5,
    measurement_iterations=50,
    allow_download=True,  # Required only if model is not already cached locally
)

results = benchmark.run(
    prompts=[
        "Explain neural networks.",
        "Explain attention mechanisms.",
    ],
    concurrency=4,
    max_tokens=128,
)

results.report(format="html", output_path="report.html")
```

### TorchTrace Profiling

```python
import torch
from inferbench import TorchTrace

model = torch.nn.Linear(64, 64)
input_tensor = torch.randn(8, 64)

profiler = TorchTrace(
    model=model,
    activities=["cpu", "cuda"],
    record_shapes=True,
    profile_memory=True,
)

with profiler:
    output = model(input_tensor)

print(profiler.report())
profiler.export_trace("chrome_trace.json")
```

### Backend / Run Comparison

```python
comparison = run_baseline.compare(run_candidate)
print(comparison.format_text())
```

---

## Metrics Overview

- **Latency (ms)**: Mean, Median, Min, Max, Std, P50, P90, P95, P99 across E2E, Model Execution, Queue Delay, TTFT, TPOT, and ITL.
- **Throughput**: Requests/s and Tokens/s computed strictly over the measured wall-clock window.
- **Tokens**: Exact tokenizer/provider counts; missing counts remain `None` rather than fabricated, and estimated counts are explicitly flagged (`tokens_estimated=True`).
- **Memory (MB)**: Distinguishes Process RSS / Peak RSS from System Memory, and PyTorch CUDA Allocated vs. CUDA Reserved memory.

See [docs/metrics.md](docs/metrics.md) for exact definitions.

---

## Visuals: Supported Providers, Inference, Monitoring & Trace Slowing

### Supported Inference Providers

InferBench supports native PyTorch, Hugging Face Transformers, vLLM, and OpenAI-compatible HTTP endpoints behind a unified benchmarking and profiling interface:

![InferBench Supported Inference Providers](docs/images/supported_providers.png)

### 1. Inference Latency & Throughput Under Concurrency

Measured across concurrency levels `1`, `5`, and `10` (`examples/llm_concurrency_and_comparison.py`): throughput peaks at `concurrency=5` (`27.66 req/s`) and drops under server contention at `concurrency=10` (`8.72 req/s`, `P95 = 1100.93 ms`).

![InferBench Concurrency Latency and Throughput](docs/images/inference_benchmark.png)

### 2. Model & System Resource Monitoring

Live background sampling via `SystemMonitor` (`examples/torchtrace_memory_profile.py`) tracks process CPU%, system CPU%, and process RSS separately from host memory and CUDA allocated/reserved memory.

![InferBench and TorchTrace Resource Monitoring](docs/images/model_monitoring.png)

### 3. Trace Model Slowing & Layer/Operator Bottlenecks

Measured overhead from `examples/torchtrace_cpu_profile.py` (20 iterations of `SmallResidualBlock`): unprofiled execution (`1.84 ms`) vs. forward-hook timing (`4.52 ms`) vs. full `TorchTrace` session with `torch.profiler` (`1536.71 ms`), alongside module-level hook timings and top `aten::` CPU self-time hotspots.

![TorchTrace Instrumentation Slowing and Hotspots](docs/images/trace_model_slowing.png)

---

## CLI Examples

```bash
inferbench --help
inferbench benchmark --help
inferbench profile --help

# Benchmark a serialized PyTorch model on CPU
inferbench benchmark --backend pytorch --model ./model.pt --device cpu --iterations 20 --format html --output report.html

# Benchmark a local or cached Transformers model
inferbench benchmark --backend transformers --model Qwen/Qwen2.5-0.5B-Instruct --iterations 10 --json

# Profile a PyTorch model with TorchTrace
inferbench profile --model-path ./model.pt --input-shape 1,16 --output ./profile_output

# Compare two saved JSON benchmark runs
inferbench compare run1.json run2.json
```

---

## Hardware Requirements

- **Minimum**: Python 3.10+, x86_64 or arm64 CPU, 4 GB RAM.
- **Optional GPU**: CUDA-capable NVIDIA GPU for CUDA timing, CUDA memory tracking, `vllm`, and `pynvml` device utilization.
- CPU-only hosts gracefully fall back to CPU profiling and CPU memory telemetry.

---

## Known Limitations

- Benchmark results are sensitive to hardware, thermal throttling, background processes, caching, prompt/input length distributions, and model precision.
- Sampling-based GPU utilization (`GPUMonitor`) is approximate and can miss sub-interval spikes.
- Layer-level forward hooks (`profile_layers=True`) introduce Python call overhead; TorchScript `ScriptModule` objects do not support PyTorch forward hooks and automatically fall back to operator-level profiling.
- Non-streaming backends do not report TTFT unless an explicit approximation is configured.

---

## Roadmap

- Open-loop Poisson / constant-rate workload arrival schedulers.
- Multi-turn conversation and prefix-cache hit-rate workloads.
- `torch.compile` and `torch.export` benchmarking presets.
- Multi-GPU tensor-parallel profiling aggregation.

---

## Documentation

- [Installation](docs/installation.md)
- [Architecture](docs/architecture.md)
- [Benchmarking Guide](docs/benchmarking.md)
- [TorchTrace Profiling Guide](docs/profiling.md)
- [Metrics Reference](docs/metrics.md)
- [Backend Integrations](docs/backend_integrations.md)

---

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

Licensed under the [MIT License](LICENSE).
