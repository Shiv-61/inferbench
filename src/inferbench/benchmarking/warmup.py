"""Warm-up execution phase isolated from measured benchmark samples."""

from __future__ import annotations

from collections.abc import Sequence

from inferbench.core.interfaces import BaseBackend, InferenceRequest
from inferbench.core.lifecycle import get_logger

logger = get_logger("inferbench.benchmarking.warmup")


def execute_warmup(
    backend: BaseBackend,
    requests: Sequence[InferenceRequest],
) -> None:
    """Execute warm-up requests without recording them into measurement statistics."""
    if not requests:
        return
    logger.info("Running %d warm-up iteration(s)...", len(requests))
    backend.warmup(requests)
