# Architecture

InferBench + TorchTrace is organized into decoupled packages with strict dependency direction and lazy optional imports:

## Package Overview

- `inferbench.core`: Pydantic v2 configuration (`BenchmarkConfig`, `BackendConfig`, `TorchTraceConfig`), secret redaction (`redact_mapping`, `SecretRedactingFilter`), exception hierarchy (`InferBenchError`, `DependencyError`, etc.), abstract interfaces (`BaseBackend`, `BaseMonitor`, `BaseProfiler`, `BaseReporter`), component registries (`BACKEND_REGISTRY`, `REPORTER_REGISTRY`), and lifecycle utilities (`LifecycleManager`, `discover_environment`).
- `inferbench.metrics`: Pure statistical and telemetry computations (`latency`, `throughput`, `tokens`, `memory`, `gpu`, `aggregation`).
- `inferbench.results`: Typed Pydantic result models (`BenchmarkResult`, `ProfileResult`, `RequestResult`, etc.), `ResultCollector`, JSON storage (`save_benchmark_result`, `load_benchmark_result`), and multi-metric `compare_results`.
- `inferbench.backends`: `AbstractBackend`, `PyTorchBackend` (with `GenericCallableAdapter` and `TextGenerationAdapter`), `TransformersBackend`, `VLLMBackend`, and `OpenAICompatibleBackend`.
- `inferbench.benchmarking`: `Benchmark`, `BenchmarkRunner`, `WorkloadGenerator`, `execute_warmup`, `RequestScheduler` (`FixedConcurrencyScheduler`), `run_sequential`, `run_concurrent_async`, and `BenchmarkComparison`.
- `inferbench.profiling`: `TorchTrace`, `CPUProfiler`, `CUDAProfiler`, `MemoryProfiler`, `OperatorProfiler`, `LayerProfiler`, and `TraceExporter`.
- `inferbench.monitoring`: `SystemMonitor`, `GPUMonitor`, `ProcessMonitor`, and optional `PrometheusExporter`.
- `inferbench.reporting`: `TextReporter`, `JSONReporter`, `CSVReporter`, `HTMLReporter`, and `ReportManager`.
- `inferbench.cli`: Typer CLI exposing `benchmark`, `profile`, `compare`, and `version`.
