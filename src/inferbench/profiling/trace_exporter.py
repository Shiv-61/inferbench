"""Trace export utilities for Chrome traces and TorchTrace JSON reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inferbench.core.exceptions import ProfilingError
from inferbench.results.models import ProfileResult


class TraceExporter:
    """Exports torch.profiler Chrome traces and structured ProfileResult JSON files."""

    @staticmethod
    def export_chrome_trace(prof: Any, output_path: str | Path) -> Path:
        """Export a finished torch.profiler session as Chrome trace JSON."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            prof.export_chrome_trace(str(target))
        except Exception as exc:
            raise ProfilingError(f"Failed to export Chrome trace to '{target}': {exc}") from exc
        return target

    @staticmethod
    def export_profile_json(result: ProfileResult, output_path: str | Path) -> Path:
        """Export a structured ProfileResult to JSON."""
        return result.save_json(output_path)
