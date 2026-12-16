"""CLI profile subcommand implementation powered by TorchTrace."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import torch
import typer

from inferbench.core.exceptions import InferBenchError
from inferbench.core.lifecycle import get_logger, resolve_device
from inferbench.profiling.torchtrace import TorchTrace

logger = get_logger("inferbench.cli.profile")


def _parse_shape(shape_str: str) -> list[int]:
    try:
        dims = [int(part.strip()) for part in shape_str.split(",") if part.strip()]
    except ValueError as exc:
        raise typer.BadParameter(
            f"Invalid --input-shape '{shape_str}': expected comma-separated integers."
        ) from exc
    if not dims or any(d <= 0 for d in dims):
        raise typer.BadParameter(
            f"Invalid --input-shape '{shape_str}': dimensions must be positive."
        )
    return dims


def _load_model_for_profiling(
    model_path: Path, device: str, *, allow_unsafe_load: bool = False
) -> torch.nn.Module:
    if not model_path.exists():
        raise InferBenchError(f"Model file does not exist: {model_path}")
    try:
        loaded = torch.jit.load(str(model_path), map_location=device)
        if isinstance(loaded, torch.nn.Module):
            loaded.eval()
            return loaded
    except Exception:
        pass
    if allow_unsafe_load:
        try:
            loaded = torch.load(str(model_path), map_location=device, weights_only=False)
        except Exception as exc:
            raise InferBenchError(
                f"Failed to load PyTorch model from '{model_path}': {exc}"
            ) from exc
    else:
        try:
            loaded = torch.load(str(model_path), map_location=device, weights_only=True)
        except Exception as exc:
            raise InferBenchError(
                f"Failed to safely load '{model_path}' with weights_only=True: {exc}. "
                "Use a TorchScript archive or pass --allow-unsafe-load only if you trust the file."
            ) from exc
    if not isinstance(loaded, torch.nn.Module):
        raise InferBenchError(
            f"Loaded artifact '{model_path}' is '{type(loaded).__name__}', expected torch.nn.Module."
        )
    loaded.eval()
    return loaded.to(device)


def profile_command(
    model_path: Annotated[
        Path,
        typer.Option("--model-path", "-m", help="Path to a TorchScript or PyTorch nn.Module file."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output directory for profile.json and trace.json."),
    ] = Path("./profile_output"),
    device: Annotated[
        str,
        typer.Option("--device", "-d", help="Execution device: auto, cpu, cuda."),
    ] = "auto",
    input_shape: Annotated[
        str,
        typer.Option("--input-shape", help="Comma-separated input tensor shape, e.g. 1,16."),
    ] = "1,16",
    iterations: Annotated[
        int,
        typer.Option("--iterations", "-n", min=1, help="Number of forward passes to profile."),
    ] = 5,
    activities: Annotated[
        str,
        typer.Option("--activities", help="Comma-separated profiler activities (cpu,cuda)."),
    ] = "cpu,cuda",
    record_shapes: Annotated[
        bool,
        typer.Option("--record-shapes/--no-record-shapes", help="Record operator tensor shapes."),
    ] = True,
    profile_memory: Annotated[
        bool,
        typer.Option("--profile-memory/--no-profile-memory", help="Track memory allocations."),
    ] = True,
    allow_unsafe_load: Annotated[
        bool,
        typer.Option(
            "--allow-unsafe-load",
            help="Allow loading pickled PyTorch files with weights_only=False.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON profile summary to stdout."),
    ] = False,
) -> None:
    """Profile a PyTorch model using TorchTrace and export trace + JSON reports."""
    try:
        resolved_dev = resolve_device(device)
        if resolved_dev.startswith("cuda") and not torch.cuda.is_available():
            raise InferBenchError(f"Requested device '{resolved_dev}' but CUDA is unavailable.")

        shape = _parse_shape(input_shape)
        model = _load_model_for_profiling(
            model_path, resolved_dev, allow_unsafe_load=allow_unsafe_load
        )
        sample_input = torch.randn(shape, device=resolved_dev)

        activity_list = [a.strip().lower() for a in activities.split(",") if a.strip()]
        output.mkdir(parents=True, exist_ok=True)
        trace_file = output / "chrome_trace.json"
        profile_json = output / "profile_result.json"

        profiler = TorchTrace(
            model=model,
            activities=activity_list,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            trace_output_path=trace_file,
        )
        with profiler, torch.inference_mode():
            for _ in range(iterations):
                _ = model(sample_input)

        profiler.result.save_json(profile_json)
        rendered = profiler.report(format="json" if json_output else "text")
        typer.echo(rendered)
        if not json_output:
            typer.echo(f"\nSaved profile JSON: {profile_json}")
            typer.echo(f"Saved Chrome trace: {trace_file}")
    except InferBenchError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        logger.exception("Unexpected error during profiling")
        typer.secho(f"Unexpected error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
