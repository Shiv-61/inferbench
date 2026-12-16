"""Workload request generation for InferBench benchmark runs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from inferbench.core.config import BenchmarkConfig
from inferbench.core.interfaces import InferenceRequest


class WorkloadGenerator:
    """Builds deterministic warmup and measurement request lists."""

    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config

    def build_requests(
        self,
        *,
        count: int,
        prompts: Sequence[str] | None = None,
        inputs: Sequence[Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stream: bool | None = None,
        phase: str = "measurement",
    ) -> list[InferenceRequest]:
        """Generate ``count`` InferenceRequest objects cycling across supplied prompts/inputs."""
        if count <= 0:
            return []

        resolved_max_tokens = max_tokens if max_tokens is not None else self.config.max_tokens
        resolved_temp = temperature if temperature is not None else self.config.temperature
        resolved_top_p = top_p if top_p is not None else self.config.top_p
        resolved_stream = stream if stream is not None else self.config.stream

        prompt_list = list(prompts) if prompts else []
        input_list = list(inputs) if inputs else []

        requests: list[InferenceRequest] = []
        for idx in range(count):
            prompt = prompt_list[idx % len(prompt_list)] if prompt_list else None
            inp = input_list[idx % len(input_list)] if input_list else None
            if prompt is None and inp is None and self.config.backend != "pytorch":
                prompt = "Summarize the key principles of efficient machine learning inference."

            requests.append(
                InferenceRequest(
                    prompt=prompt,
                    inputs=inp,
                    max_tokens=resolved_max_tokens,
                    temperature=resolved_temp,
                    top_p=resolved_top_p,
                    stream=resolved_stream,
                    metadata={"phase": phase, "iteration": idx},
                )
            )
        return requests
