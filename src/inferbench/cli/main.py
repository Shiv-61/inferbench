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


@app.command("serve")
def serve_command(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind address for the live workbench telemetry server."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Port to listen on."),
    ] = 8765,
    interval: Annotated[
        float,
        typer.Option("--interval", min=0.05, max=60.0, help="System metric sampling interval (s)."),
    ] = 0.5,
    artifacts_dir: Annotated[
        list[Path] | None,
        typer.Option("--artifacts-dir", help="Directories to scan for real InferBench JSON files."),
    ] = None,
    static_dir: Annotated[
        Path | None,
        typer.Option("--static-dir", help="Optional built frontend/dist directory to serve."),
    ] = None,
) -> None:
    """Start the live InferBench telemetry + artifact server for the Workbench UI."""
    from inferbench.monitoring.server import WorkbenchServer

    dirs = artifacts_dir or [Path("benchmark_results"), Path("profile_output")]
    resolved_static = static_dir
    if resolved_static is None:
        default_dist = Path("frontend/dist")
        if default_dist.is_dir():
            resolved_static = default_dist

    server = WorkbenchServer(
        host=host,
        port=port,
        interval_seconds=interval,
        artifact_dirs=dirs,
        static_dir=resolved_static,
    )
    typer.echo(f"InferBench Workbench server running at http://{host}:{port}")
    typer.echo(f"  Live telemetry : http://{host}:{port}/api/telemetry/live")
    typer.echo(f"  SSE stream     : http://{host}:{port}/api/telemetry/stream")
    typer.echo(f"  Artifacts      : http://{host}:{port}/api/artifacts")
    server.serve_forever()


@app.command("version")
def version_command() -> None:
    """Display the installed InferBench version."""
    typer.echo(f"inferbench {__version__}")


if __name__ == "__main__":
    app()
