"""Unit tests for the InferBench Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from typer.testing import CliRunner

from inferbench.cli.main import app

runner = CliRunner()


class _CLITestNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def test_cli_help_and_version() -> None:
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    assert "benchmark" in res.stdout
    assert "profile" in res.stdout
    assert "compare" in res.stdout

    assert runner.invoke(app, ["benchmark", "--help"]).exit_code == 0
    assert runner.invoke(app, ["profile", "--help"]).exit_code == 0

    ver = runner.invoke(app, ["version"])
    assert ver.exit_code == 0
    assert "inferbench" in ver.stdout


def test_cli_benchmark_profile_and_compare_e2e(tmp_path: Path) -> None:
    model_file = tmp_path / "tiny.pt"
    scripted = torch.jit.script(_CLITestNet())
    scripted.save(str(model_file))

    run1_json = tmp_path / "run1.json"
    run2_json = tmp_path / "run2.json"

    res1 = runner.invoke(
        app,
        [
            "benchmark",
            "--backend",
            "pytorch",
            "--model",
            str(model_file),
            "--device",
            "cpu",
            "--batch-size",
            "1",
            "--warmup",
            "1",
            "--iterations",
            "3",
            "--json",
            "--output",
            str(run1_json),
        ],
    )
    assert res1.exit_code == 0, res1.output
    data1 = json.loads(res1.stdout)
    assert data1["backend"] == "pytorch"
    assert data1["throughput"]["completed_requests"] == 3
    assert run1_json.exists()

    res2 = runner.invoke(
        app,
        [
            "benchmark",
            "--backend",
            "pytorch",
            "--model",
            str(model_file),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--warmup",
            "1",
            "--iterations",
            "3",
            "--json",
            "--output",
            str(run2_json),
        ],
    )
    assert res2.exit_code == 0, res2.output

    comp = runner.invoke(app, ["compare", str(run1_json), str(run2_json)])
    assert comp.exit_code == 0, comp.output
    assert "Comparison:" in comp.stdout
    assert "Trade-offs" in comp.stdout

    prof_dir = tmp_path / "profile_out"
    prof = runner.invoke(
        app,
        [
            "profile",
            "--model-path",
            str(model_file),
            "--device",
            "cpu",
            "--input-shape",
            "2,8",
            "--iterations",
            "2",
            "--activities",
            "cpu",
            "--output",
            str(prof_dir),
        ],
    )
    assert prof.exit_code == 0, prof.output
    assert (prof_dir / "profile_result.json").exists()
    assert (prof_dir / "chrome_trace.json").exists()


def test_cli_error_exit_code_on_missing_model(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        ["benchmark", "--backend", "pytorch", "--model", str(tmp_path / "nope.pt")],
    )
    assert res.exit_code == 1


def test_cli_additional_flags_compare_json_and_unsafe_pickle(tmp_path: Path) -> None:
    model_file = tmp_path / "tiny.pt"
    torch.jit.script(_CLITestNet()).save(str(model_file))

    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("prompt one\nprompt two\n", encoding="utf-8")

    r1 = tmp_path / "r1.json"
    r2 = tmp_path / "r2.json"
    res1 = runner.invoke(
        app,
        [
            "benchmark",
            "--backend",
            "pytorch",
            "--model",
            str(model_file),
            "--device",
            "cpu",
            "--input-shape",
            "8",
            "--prompts-file",
            str(prompts_file),
            "--warmup",
            "0",
            "--iterations",
            "2",
            "--json",
            "--output",
            str(r1),
        ],
    )
    assert res1.exit_code == 0, res1.output

    res2 = runner.invoke(
        app,
        [
            "benchmark",
            "--backend",
            "pytorch",
            "--model",
            str(model_file),
            "--device",
            "cpu",
            "--warmup",
            "0",
            "--iterations",
            "2",
            "--json",
            "--output",
            str(r2),
        ],
    )
    assert res2.exit_code == 0, res2.output

    cmp_out = tmp_path / "cmp.json"
    cmp_res = runner.invoke(
        app,
        ["compare", str(r1), str(r2), "--json", "--output", str(cmp_out)],
    )
    assert cmp_res.exit_code == 0, cmp_res.output
    assert json.loads(cmp_out.read_text(encoding="utf-8"))["baseline_backend"] == "pytorch"

    cmp_missing = runner.invoke(app, ["compare", str(tmp_path / "missing.json"), str(r2)])
    assert cmp_missing.exit_code == 1

    bad_shape = runner.invoke(
        app,
        ["benchmark", "--backend", "pytorch", "--model", str(model_file), "--input-shape", "0,-1"],
    )
    assert bad_shape.exit_code != 0

    pickled = tmp_path / "pickled.pt"
    torch.save(_CLITestNet(), str(pickled))

    blocked = runner.invoke(
        app,
        ["profile", "--model-path", str(pickled), "--device", "cpu", "--input-shape", "1,8"],
    )
    assert blocked.exit_code == 1

    allowed = runner.invoke(
        app,
        [
            "profile",
            "--model-path",
            str(pickled),
            "--device",
            "cpu",
            "--input-shape",
            "1,8",
            "--iterations",
            "1",
            "--activities",
            "cpu",
            "--allow-unsafe-load",
            "--json",
            "--output",
            str(tmp_path / "prof_unsafe"),
        ],
    )
    assert allowed.exit_code == 0, allowed.output
    assert json.loads(allowed.stdout)["duration_ms"] > 0.0
