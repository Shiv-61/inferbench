"""Executable example: benchmarking a vLLM model (requires inferbench[vllm])."""

from __future__ import annotations

import argparse

from inferbench import Benchmark
from inferbench.core.exceptions import DependencyError, ModelLoadError


def main() -> None:
    parser = argparse.ArgumentParser(description="InferBench vLLM example")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = parser.parse_args()

    benchmark = Benchmark(
        backend="vllm",
        model=args.model,
        warmup_iterations=2,
        measurement_iterations=5,
    )
    try:
        results = benchmark.run(
            prompts=["Summarize KV caching in transformer inference."],
            max_tokens=64,
        )
        print(results.report(format="text"))
    except (DependencyError, ModelLoadError) as exc:
        print(f"vLLM example skipped: {exc}")


if __name__ == "__main__":
    main()
