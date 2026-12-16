"""CLI benchmark subcommand implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from inferbench.benchmarking.benchmark import Benchmark
from inferbench.core.config import ExecutionMode, PrecisionType
from inferbench.core.exceptions import InferBenchError
from inferbench.core.lifecycle import get_logger

logger = get_logger("inferbench.cli.benchmark")


def _load_prompts(prompts: list[str], prompts_file: Path | None) -> list[str] | None:
    collected = list(prompts)
    if prompts_file is not None:
        if not prompts_file.exists():
            raise typer.BadParameter(f"Prompts file does not exist: {prompts_file}")
        lines = [
            line.strip()
            for line in prompts_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        collected.extend(lines)
    return collected or None


def benchmark_command(
    backend: Annotated[
        str,
        typer.Option(
            "--backend", "-b", help="Backend: pytorch, transformers, vllm, or openai_api."
        ),
    ] = "pytorch",
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Model path or identifier."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", "-d", help="Execution device: auto, cpu, cuda, cuda:0, mps."),
    ] = "auto",
    precision: Annotated[
        PrecisionType,
        typer.Option("--precision", help="Precision mode: auto, fp32, fp16, bf16, int8."),
    ] = PrecisionType.AUTO,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", min=1, help="Inference batch size."),
    ] = 1,
    input_shape: Annotated[
        str | None,
        typer.Option(
            "--input-shape",
            help="Comma-separated per-sample tensor shape for PyTorch models, e.g. 16 or 3,224,224.",
        ),
    ] = None,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", "-c", min=1, help="Concurrent request worker count."),
    ] = 1,
    warmup: Annotated[
        int,
        typer.Option("--warmup", "-w", min=0, help="Warm-up iterations excluded from metrics."),
    ] = 3,
    iterations: Annotated[
        int,
        typer.Option("--iterations", "-n", min=1, help="Measured inference iterations."),
    ] = 20,
    max_tokens: Annotated[
        int,
        typer.Option("--max-tokens", min=1, help="Maximum generated tokens per request."),
    ] = 128,
    temperature: Annotated[
        float,
        typer.Option("--temperature", min=0.0, max=2.0, help="Sampling temperature."),
    ] = 0.0,
    stream: Annotated[
        bool,
        typer.Option("--stream", help="Enable streaming responses where supported."),
    ] = False,
    execution_mode: Annotated[
        ExecutionMode,
        typer.Option("--mode", help="Execution mode: auto, sync, or async."),
    ] = ExecutionMode.AUTO,
    prompt: Annotated[
        list[str] | None,
        typer.Option("--prompt", "-p", help="Prompt text (repeatable)."),
    ] = None,
    prompts_file: Annotated[
        Path | None,
        typer.Option("--prompts-file", help="Path to newline-delimited prompts file."),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Base URL for OpenAI-compatible HTTP endpoints."),
    ] = None,
    api_key_env: Annotated[
        str,
        typer.Option("--api-key-env", help="Environment variable holding the API key."),
    ] = "OPENAI_API_KEY",
    allow_download: Annotated[
        bool,
        typer.Option(
            "--allow-download",
            help="Explicitly allow downloading remote Hugging Face models if not cached.",
        ),
    ] = False,
    allow_unsafe_load: Annotated[
        bool,
        typer.Option(
            "--allow-unsafe-load",
            help="Allow loading pickled PyTorch files with weights_only=False.",
        ),
    ] = False,
    timeout: Annotated[
        float,
        typer.Option("--timeout", min=0.1, help="Per-request timeout in seconds."),
    ] = 60.0,
    report_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: text, json, csv, html."),
    ] = "text",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save the rendered report."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON output to stdout."),
    ] = False,
) -> None:
    """Run an InferBench inference benchmark against a selected backend."""
    prompt_list = _load_prompts(prompt or [], prompts_file)
    effective_format = "json" if json_output else report_format
    parsed_shape: list[int] | None = None
    if input_shape is not None:
        try:
            dims = [int(part.strip()) for part in input_shape.split(",") if part.strip()]
            if not dims or any(d <= 0 for d in dims):
                raise ValueError
            parsed_shape = dims
        except ValueError as exc:
            raise typer.BadParameter(
                f"Invalid --input-shape '{input_shape}': expected positive comma-separated ints."
            ) from exc

    try:
        bm = Benchmark(
            backend=backend,
            model=model,
            device=device,
            precision=precision,
            batch_size=batch_size,
            concurrency=concurrency,
            warmup_iterations=warmup,
            measurement_iterations=iterations,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=stream,
            execution_mode=execution_mode,
            base_url=base_url,
            api_key_env=api_key_env,
            allow_download=allow_download,
            allow_unsafe_load=allow_unsafe_load,
            timeout_seconds=timeout,
        )
        if parsed_shape is not None:
            bm.config.extra["input_shape"] = parsed_shape
        result = bm.run(prompts=prompt_list)
        rendered = result.report(format=effective_format, output_path=output)
        typer.echo(rendered)
        if output is not None and not json_output:
            typer.echo(f"\nReport saved to: {output}")
    except InferBenchError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        logger.exception("Unexpected error during benchmark")
        typer.secho(f"Unexpected error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
