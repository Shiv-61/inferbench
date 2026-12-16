"""Request schedulers designed for fixed-concurrency and future open-loop workloads."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from inferbench.core.interfaces import InferenceRequest


@dataclass(slots=True)
class ScheduledRequest:
    """A request paired with the perf_counter timestamp at which it was enqueued."""

    request: InferenceRequest
    enqueued_at_perf: float


class RequestScheduler(ABC):
    """Abstract scheduler responsible for feeding requests into a bounded queue."""

    @abstractmethod
    async def schedule(
        self,
        requests: Sequence[InferenceRequest],
        queue: asyncio.Queue[ScheduledRequest | None],
        worker_count: int,
    ) -> None:
        """Enqueue requests and sentinel values for ``worker_count`` workers."""


class FixedConcurrencyScheduler(RequestScheduler):
    """Closed-loop scheduler that enqueues requests up to queue capacity immediately."""

    async def schedule(
        self,
        requests: Sequence[InferenceRequest],
        queue: asyncio.Queue[ScheduledRequest | None],
        worker_count: int,
    ) -> None:
        try:
            for req in requests:
                await queue.put(ScheduledRequest(request=req, enqueued_at_perf=time.perf_counter()))
        finally:
            for _ in range(worker_count):
                await queue.put(None)
