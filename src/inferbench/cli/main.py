"""Main Typer CLI entrypoint for InferBench + TorchTrace."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from inferbench.cli.benchmark import benchmark_command
from inferbench.cli.profile import profile_command
from inferbench.core.exceptions import InferBenchError
from inferbench.results.comparison import compare_results
from inferbench.results.storage import load_benchmark_result
from inferbench.version import __version__

app = typer.Typer(
    name="inferbench",
    help="InferBench + TorchTrace: AI inference benchmarking and PyTorch profiling CLI.",
    no_args_is_help=True,
    add_completion=False,
)

app.command("benchmark")(benchmark_command)
app.command("profile")(profile_command)


@app.command("compare")
def compare_command(
    baseline: Annotated[Path, typer.Argument(help="Path to baseline benchmark JSON result.")],
    candidate: Annotated[Path, typer.Argument(help="Path to candidate benchmark JSON result.")],
    report_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Comparison format: text, json, or html."),
    ] = "text",
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit comparison output as JSON."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save comparison output."),
    ] = None,
) -> None:
    """Compare two saved InferBench JSON results across latency, throughput, and memory."""
    try:
        res_a = load_benchmark_result(baseline)
        res_b = load_benchmark_result(candidate)
        comp = compare_results(res_a, res_b)
        fmt = "json" if json_output else report_format.strip().lower()
        if fmt == "json":
            rendered = comp.to_json(indent=2)
        elif fmt == "html":
            rendered = comp.to_html()
        elif fmt == "text":
            rendered = comp.format_text()
        else:
            raise InferBenchError(
                f"Unsupported comparison format '{fmt}'. Use text, json, or html."
            )
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
        typer.echo(rendered)
    except InferBenchError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("version")
def version_command() -> None:
    """Display the installed InferBench version."""
    typer.echo(f"inferbench {__version__}")


if __name__ == "__main__":
    app()
