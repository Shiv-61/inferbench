"""Unit tests for the live InferBench Workbench HTTP + SSE telemetry server."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

from inferbench.monitoring.server import WorkbenchServer


def test_workbench_server_live_telemetry_pipeline_and_artifacts(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    sample_artifact = artifacts_dir / "sample_profile.json"
    sample_artifact.write_text(
        json.dumps({"duration_ms": 5.0, "operators": [], "layers": [], "memory": {}}),
        encoding="utf-8",
    )

    static_dir = tmp_path / "dist"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>Workbench</body></html>", encoding="utf-8")

    with WorkbenchServer(
        host="127.0.0.1",
        port=0,
        interval_seconds=0.05,
        artifact_dirs=[artifacts_dir],
        static_dir=static_dir,
    ) as server:
        time.sleep(0.08)
        with httpx.Client(base_url=server.url, timeout=5.0) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            live = client.get("/api/telemetry/live")
            assert live.status_code == 200
            payload = live.json()
            assert payload["memory"]["process_rss_mb"] > 0.0
            assert len(payload["system_samples"]) >= 1
            stages = payload["pipeline"]["stages"]
            assert [s["id"] for s in stages] == [
                "os_probes",
                "inferbench_collectors",
                "transport",
                "dashboard_store",
            ]
            assert stages[0]["metrics"]["rss_bytes"] > 0

            arts = client.get("/api/artifacts")
            assert arts.status_code == 200
            items = arts.json()["artifacts"]
            assert len(items) == 1
            assert items[0]["name"] == "sample_profile.json"

            # Verify SSE stream emits at least one real telemetry frame
            with client.stream("GET", "/api/telemetry/stream") as stream_resp:
                assert stream_resp.status_code == 200
                lines = []
                for line in stream_resp.iter_lines():
                    lines.append(line)
                    if line.startswith("data:"):
                        event_data = json.loads(line[5:].strip())
                        assert event_data["seq"] >= 1
                        assert "pipeline" in event_data
                        break

            static_resp = client.get("/")
            assert static_resp.status_code == 200
            assert "Workbench" in static_resp.text
