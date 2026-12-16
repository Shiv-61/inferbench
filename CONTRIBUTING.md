# Contributing to InferBench + TorchTrace

Thank you for your interest in contributing to InferBench + TorchTrace!

## Development Setup

1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```
2. Install pre-commit hooks:
   ```bash
   pre-commit install
   ```

## Quality Checks

Run linting, type checking, and tests before opening a pull request:

```bash
ruff check src tests examples
ruff format --check src tests examples
mypy src
pytest
```

## Guidelines

- Keep optional dependencies (`transformers`, `vllm`, `nvidia-ml-py`, `prometheus-client`) lazy-imported and strictly optional.
- Never assume CUDA or GPU hardware is available; guard GPU code and add CPU fallback tests.
- Never log secrets, API keys, or sensitive prompt payloads.
- Add unit tests for all new features and bug fixes.
