# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-16

### Added
- Initial release of **InferBench + TorchTrace**.
- Core configuration, exception hierarchy, registry, and lifecycle utilities.
- Metrics engine covering latency percentiles, wall-clock throughput, LLM token metrics (TTFT, TPOT, ITL), and CPU/GPU memory stats.
- Inference backends: native PyTorch, Hugging Face Transformers (optional), vLLM (optional), and OpenAI-compatible HTTP API.
- Benchmarking runner with warm-up isolation, sequential and async concurrent execution, queueing delay tracking, and run comparisons.
- TorchTrace PyTorch profiling engine with `torch.profiler`, operator-level timing, memory tracking, forward-hook layer profiling, and Chrome trace export.
- JSON, CSV, and self-contained HTML reporting.
- Optional Prometheus metrics exporter and Typer-based `inferbench` CLI.
