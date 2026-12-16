# InferBench + TorchTrace Development Plan

## Overview
Production-grade, modular Python open-source library for AI inference benchmarking (**InferBench**) and PyTorch model profiling (**TorchTrace**).

## Milestones & Checklist

### Milestone 1: Project Foundation
- [x] Initialize git, `pyproject.toml` (Hatchling), `.gitignore`, `.pre-commit-config.yaml`, `LICENSE`, `CHANGELOG.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`
- [x] `src/inferbench/version.py` & `src/inferbench/__init__.py`
- [x] `core/exceptions.py`, `core/config.py`, `core/interfaces.py`, `core/registry.py`, `core/lifecycle.py`
- [x] Unit tests for core module (`tests/unit/test_core.py`)

### Milestone 2: Metrics & Results Engine
- [x] `metrics/latency.py`, `metrics/throughput.py`, `metrics/tokens.py`, `metrics/memory.py`, `metrics/gpu.py`, `metrics/aggregation.py`
- [x] `results/models.py`, `results/collector.py`, `results/storage.py`, `results/comparison.py`
- [x] Unit tests for metrics and results (`tests/unit/test_metrics.py`, `tests/unit/test_results.py`)

### Milestone 3: PyTorch Backend
- [x] `backends/base.py`, `backends/pytorch.py`
- [x] Unit tests for PyTorch backend (`tests/unit/test_pytorch_backend.py`)

### Milestone 4: InferBench Runner & Reporting Engine
- [x] `benchmarking/workload.py`, `benchmarking/warmup.py`, `benchmarking/scheduler.py`, `benchmarking/concurrency.py`, `benchmarking/runner.py`, `benchmarking/comparison.py`, `benchmarking/benchmark.py`
- [x] `reporting/reporter.py`, `reporting/json_report.py`, `reporting/csv_report.py`, `reporting/html_report.py`
- [x] Unit & integration tests (`tests/unit/test_benchmark_runner.py`, `tests/unit/test_reporting.py`, `tests/integration/test_pytorch_e2e.py`)

### Milestone 5: TorchTrace & System Monitoring
- [x] `monitoring/system_monitor.py`, `monitoring/gpu_monitor.py`, `monitoring/process_monitor.py`
- [x] `profiling/profiler.py`, `profiling/cpu_profiler.py`, `profiling/cuda_profiler.py`, `profiling/memory_profiler.py`, `profiling/operator_profiler.py`, `profiling/trace_exporter.py`, `profiling/torchtrace.py`
- [x] Unit & performance overhead tests (`tests/unit/test_torchtrace.py`, `tests/unit/test_monitoring.py`, `tests/performance/test_overhead.py`)

### Milestone 6: Optional Backends (Transformers, vLLM, OpenAI-Compatible API)
- [x] `backends/transformers.py`, `backends/vllm.py`, `backends/openai_api.py`
- [x] Mocked backend unit tests (`tests/unit/test_backends_optional.py`)

### Milestone 7: CLI & Prometheus Integration
- [x] `monitoring/prometheus.py`
- [x] `cli/main.py`, `cli/benchmark.py`, `cli/profile.py`
- [x] CLI & Prometheus tests (`tests/unit/test_cli.py`, `tests/unit/test_prometheus.py`)

### Milestone 8: Documentation, Examples, CI/CD & Packaging Validation
- [x] `README.md`, `docs/*.md`
- [x] `examples/*.py`
- [x] `.github/workflows/tests.yml`, `.github/workflows/publish.yml`
- [x] Full validation: `ruff`, `mypy`, `pytest --cov`, examples execution, wheel & sdist build
