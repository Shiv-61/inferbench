"""Executable example: benchmarking a Hugging Face Transformers model."""

from __future__ import annotations

import argparse

from inferbench import Benchmark
from inferbench.core.exceptions import DependencyError, ModelLoadError


def main() -> None:
    parser = argparse.ArgumentParser(description="InferBench Transformers example")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading weights if not already cached locally.",
    )
    args = parser.parse_args()

    benchmark = Benchmark(
        backend="transformers",
        model=args.model,
        device="auto",
        warmup_iterations=2,
        measurement_iterations=5,
        allow_download=args.allow_download,
    )
    try:
        results = benchmark.run(
            prompts=[
                "Explain neural networks in two sentences.",
                "Explain attention mechanisms concisely.",
            ],
            max_tokens=32,
        )
        print(results.report(format="text"))
    except (DependencyError, ModelLoadError) as exc:
        print(f"Transformers example skipped: {exc}")


if __name__ == "__main__":
    main()
