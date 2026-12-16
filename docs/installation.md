# Installation Guide

## Core Installation

InferBench + TorchTrace requires Python 3.10 or newer:

```bash
pip install inferbench
```

Core dependencies installed automatically:

- `torch`
- `numpy`
- `pydantic`
- `httpx`
- `psutil`
- `typer`

## Optional Extras

Install only the integrations you need:

```bash
# Hugging Face Transformers + Accelerate
pip install "inferbench[transformers]"

# vLLM serving engine (Linux + CUDA recommended)
pip install "inferbench[vllm]"

# NVIDIA Management Library (NVML) GPU telemetry
pip install "inferbench[nvidia]"

# Prometheus metrics exposition
pip install "inferbench[prometheus]"
```

## Development Installation

```bash
git clone https://github.com/inferbench/inferbench.git
cd inferbench
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Verify installation:

```bash
inferbench version
pytest
```
