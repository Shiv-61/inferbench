"""JSON report formatter for InferBench."""

from __future__ import annotations

from inferbench.core.exceptions import ReportingError
from inferbench.core.interfaces import BaseReporter
from inferbench.core.registry import REPORTER_REGISTRY
from inferbench.results.models import BenchmarkResult


@REPORTER_REGISTRY.register("json")
class JSONReporter(BaseReporter):
    """Exports BenchmarkResult to structured, machine-readable JSON."""

    format_name = "json"

    def __init__(self, indent: int = 2) -> None:
        self.indent = indent

    def render(self, result: BenchmarkResult) -> str:
        if not isinstance(result, BenchmarkResult):
            raise ReportingError("JSONReporter expects a BenchmarkResult instance")
        return result.to_json(indent=self.indent)
