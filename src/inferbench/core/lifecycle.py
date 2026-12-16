"""Lifecycle, logging, secret redaction, and environment discovery utilities."""

from __future__ import annotations

import logging
import os
import platform
import random
import re
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from typing import Any

from inferbench.version import __version__

_SECRET_PATTERN = re.compile(
    r"(?i)(bearer\s+|sk-[a-zA-Z0-9_-]{8,}|api[_-]?key['\"]?\s*[:=]\s*['\"]?[^\s,'\"]+)"
)


class SecretRedactingFilter(logging.Filter):
    """Logging filter that masks common bearer tokens and API keys."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_text(arg) if isinstance(arg, str) else arg for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_text(v) if isinstance(v, str) else v for k, v in record.args.items()
                }
        return True


def redact_text(value: str) -> str:
    """Mask likely API keys or bearer tokens in free-form log strings."""
    return _SECRET_PATTERN.sub("***REDACTED***", value)


def get_logger(name: str = "inferbench", level: int | None = None) -> logging.Logger:
    """Return a configured InferBench logger with secret redaction enabled."""
    logger = logging.getLogger(name)
    if not any(isinstance(f, SecretRedactingFilter) for f in logger.filters):
        logger.addFilter(SecretRedactingFilter())
    if not logger.handlers and name == "inferbench":
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    if level is not None:
        logger.setLevel(level)
    elif logger.level == logging.NOTSET and name == "inferbench":
        logger.setLevel(logging.INFO)
    return logger


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def set_deterministic_seed(seed: int | None) -> None:
    """Apply random seeds across Python, NumPy, and PyTorch when configured."""
    if seed is None:
        return
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def resolve_device(device: str) -> str:
    """Resolve 'auto' device selection gracefully without assuming CUDA."""
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def discover_environment() -> dict[str, Any]:
    """Collect non-sensitive host, Python, CPU, PyTorch, and GPU metadata."""
    torch_version: str | None = None
    cuda_available = False
    cuda_version: str | None = None
    gpu_name: str | None = None
    gpu_count = 0

    try:
        import torch

        torch_version = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = getattr(torch.version, "cuda", None)
        if cuda_available:
            gpu_count = int(torch.cuda.device_count())
            if gpu_count > 0:
                gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    cpu_info = platform.processor() or platform.machine() or "unknown"
    return {
        "library_version": __version__,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "os": f"{platform.system()} {platform.release()}",
        "platform": sys.platform,
        "cpu_info": cpu_info,
        "cpu_count_logical": os.cpu_count() or 1,
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "gpu_model": gpu_name,
        "gpu_count": gpu_count,
    }


class LifecycleManager:
    """Tracks cleanup callbacks and context managers for safe teardown."""

    def __init__(self) -> None:
        self._stack = ExitStack()
        self._closed = False

    def register_callback(self, callback: Any, *args: Any, **kwargs: Any) -> None:
        self._stack.callback(callback, *args, **kwargs)

    def enter_context(self, cm: Any) -> Any:
        return self._stack.enter_context(cm)

    def close(self) -> None:
        if not self._closed:
            self._stack.close()
            self._closed = True

    def __enter__(self) -> LifecycleManager:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
