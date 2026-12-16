"""Persistence helpers for loading and saving benchmark and profile results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from inferbench.core.exceptions import ReportingError
from inferbench.results.models import BenchmarkResult, ProfileResult


def save_benchmark_result(result: BenchmarkResult, path: str | Path) -> Path:
    """Save a BenchmarkResult to JSON on disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(result.to_json(indent=2), encoding="utf-8")
    return target


def load_benchmark_result(path: str | Path) -> BenchmarkResult:
    """Load and validate a BenchmarkResult from a JSON file."""
    source = Path(path)
    if not source.exists():
        raise ReportingError(f"Benchmark result file not found: {source}")
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
        return cast(BenchmarkResult, BenchmarkResult.model_validate(data))
    except Exception as exc:
        raise ReportingError(f"Failed to load BenchmarkResult from '{source}': {exc}") from exc


def save_profile_result(result: ProfileResult, path: str | Path) -> Path:
    """Save a ProfileResult to JSON on disk."""
    return result.save_json(path)


def load_profile_result(path: str | Path) -> ProfileResult:
    """Load and validate a ProfileResult from a JSON file."""
    source = Path(path)
    if not source.exists():
        raise ReportingError(f"Profile result file not found: {source}")
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
        return cast(ProfileResult, ProfileResult.model_validate(data))
    except Exception as exc:
        raise ReportingError(f"Failed to load ProfileResult from '{source}': {exc}") from exc
