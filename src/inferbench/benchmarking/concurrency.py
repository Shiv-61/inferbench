"""Sequential and bounded-concurrency async execution engines."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence

from inferbench.benchmarking.scheduler import (
    FixedConcurrencyScheduler,
    RequestScheduler,
    ScheduledRequest,
)
from inferbench.core.interfaces import BaseBackend, InferenceRequest, InferenceResponse
from inferbench.metrics.latency import compute_tpot_ms
from inferbench.results.models import RequestResult


def _response_to_result(
    request: InferenceRequest,
    response: InferenceResponse,
    *,
    e2e_latency_ms: float,
    queue_delay_ms: float,
    started_at_perf: float,
    finished_at_perf: float,
) -> RequestResult:
    tpot_ms = compute_tpot_ms(
        total_latency_ms=response.model_latency_ms
        if response.model_latency_ms is not None
        else e2e_latency_ms,
        output_tokens=response.output_tokens,
        ttft_ms=response.ttft_ms,
    )
    return RequestResult(
        request_id=request.request_id,
        success=True,
        e2e_latency_ms=e2e_latency_ms,
        model_latency_ms=response.model_latency_ms,
        queue_delay_ms=queue_delay_ms,
        ttft_ms=response.ttft_ms,
        ttft_estimated=response.ttft_estimated,
        tpot_ms=tpot_ms,
        itl_ms=list(response.itl_ms),
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        tokens_estimated=response.tokens_estimated,
        token_source=response.token_source,
        finish_reason=response.finish_reason,
        started_at_perf=started_at_perf,
        finished_at_perf=finished_at_perf,
    )


def run_sequential(
    backend: BaseBackend,
    requests: Sequence[InferenceRequest],
) -> tuple[list[RequestResult], float]:
    """Execute requests sequentially and return (results, wall_time_seconds)."""
    results: list[RequestResult] = []
    wall_start = time.perf_counter()

    for req in requests:
        start = time.perf_counter()
        try:
            response = backend.generate(req)
            finish = time.perf_counter()
            e2e_ms = (finish - start) * 1000.0
            results.append(
                _response_to_result(
                    req,
                    response,
                    e2e_latency_ms=e2e_ms,
                    queue_delay_ms=0.0,
                    started_at_perf=start,
                    finished_at_perf=finish,
                )
            )
        except Exception as exc:
            finish = time.perf_counter()
            results.append(
                RequestResult(
                    request_id=req.request_id,
                    success=False,
                    error=f"{type(exc).__name__}: {exc}",
                    e2e_latency_ms=(finish - start) * 1000.0,
                    started_at_perf=start,
                    finished_at_perf=finish,
                )
            )

    wall_seconds = max(0.0, time.perf_counter() - wall_start)
    return results, wall_seconds


async def run_concurrent_async(
    backend: BaseBackend,
    requests: Sequence[InferenceRequest],
    *,
    concurrency: int,
    timeout_seconds: float,
    max_queue_size: int = 1024,
    scheduler: RequestScheduler | None = None,
) -> tuple[list[RequestResult], float]:
    """Execute requests concurrently with bounded queueing, timeouts, and failure isolation."""
    if not requests:
        return [], 0.0

    worker_count = max(1, min(concurrency, len(requests)))
    queue_capacity = max(worker_count, max_queue_size)
    queue: asyncio.Queue[ScheduledRequest | None] = asyncio.Queue(maxsize=queue_capacity)
    active_scheduler = scheduler or FixedConcurrencyScheduler()
    results: list[RequestResult] = []
    results_lock = asyncio.Lock()

    async def _worker() -> None:
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done()
                return

            req = item.request
            start = time.perf_counter()
            queue_delay_ms = max(0.0, (start - item.enqueued_at_perf) * 1000.0)
            try:
                response = await asyncio.wait_for(
                    backend.generate_async(req),
                    timeout=timeout_seconds,
                )
                finish = time.perf_counter()
                record = _response_to_result(
                    req,
                    response,
                    e2e_latency_ms=(finish - start) * 1000.0,
                    queue_delay_ms=queue_delay_ms,
                    started_at_perf=start,
                    finished_at_perf=finish,
                )
            except asyncio.TimeoutError:
                finish = time.perf_counter()
                record = RequestResult(
                    request_id=req.request_id,
                    success=False,
                    error=f"BenchmarkTimeoutError: request exceeded {timeout_seconds:.2f}s",
                    e2e_latency_ms=(finish - start) * 1000.0,
                    queue_delay_ms=queue_delay_ms,
                    started_at_perf=start,
                    finished_at_perf=finish,
                )
            except asyncio.CancelledError:
                finish = time.perf_counter()
                record = RequestResult(
                    request_id=req.request_id,
                    success=False,
                    error="CancelledError: request cancelled",
                    e2e_latency_ms=(finish - start) * 1000.0,
                    queue_delay_ms=queue_delay_ms,
                    started_at_perf=start,
                    finished_at_perf=finish,
                )
                async with results_lock:
                    results.append(record)
                queue.task_done()
                raise
            except Exception as exc:
                finish = time.perf_counter()
                record = RequestResult(
                    request_id=req.request_id,
                    success=False,
                    error=f"{type(exc).__name__}: {exc}",
                    e2e_latency_ms=(finish - start) * 1000.0,
                    queue_delay_ms=queue_delay_ms,
                    started_at_perf=start,
                    finished_at_perf=finish,
                )

            async with results_lock:
                results.append(record)
            queue.task_done()

    wall_start = time.perf_counter()
    workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
    producer = asyncio.create_task(active_scheduler.schedule(requests, queue, worker_count))

    try:
        await asyncio.gather(producer, *workers)
    except asyncio.CancelledError:
        producer.cancel()
        for w in workers:
            w.cancel()
        await asyncio.gather(producer, *workers, return_exceptions=True)
        raise

    wall_seconds = max(0.0, time.perf_counter() - wall_start)
    return results, wall_seconds
