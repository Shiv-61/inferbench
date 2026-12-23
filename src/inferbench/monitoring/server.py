"""Opt-in HTTP + SSE server streaming real InferBench system metrics and artifacts."""

from __future__ import annotations

import contextlib
import json
import mimetypes
import os
import threading
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psutil

from inferbench.core.lifecycle import discover_environment, get_logger, utc_now_iso
from inferbench.metrics.gpu import collect_gpu_stats, is_nvml_available
from inferbench.metrics.memory import collect_memory_metrics
from inferbench.monitoring.system_monitor import SystemMonitor
from inferbench.results.models import SystemUtilizationSample

logger = get_logger("inferbench.monitoring.server")

_MAX_ARTIFACT_BYTES = 25 * 1024 * 1024


class LiveTelemetryHub:
    """Collects real host, process, memory, GPU, and artifact telemetry for the dashboard."""

    def __init__(
        self,
        *,
        interval_seconds: float = 0.5,
        max_samples: int = 120,
        artifact_dirs: Sequence[str | Path] = ("benchmark_results", "profile_output"),
    ) -> None:
        self.interval_seconds = max(0.05, interval_seconds)
        self.max_samples = max(10, max_samples)
        self.artifact_dirs = [Path(d) for d in artifact_dirs]
        self._monitor = SystemMonitor(interval_seconds=self.interval_seconds)
        self._env = discover_environment()
        self._lock = threading.Lock()
        self._seq = 0
        self._started = False

    def start(self) -> None:
        if not self._started:
            self._monitor.start()
            self._started = True

    def stop(self) -> None:
        if self._started:
            self._monitor.stop()
            self._started = False

    def _recent_samples(self) -> list[dict[str, Any]]:
        snap = self._monitor.snapshot()
        raw = snap.get("samples", [])[-self.max_samples :]
        out: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, SystemUtilizationSample):
                out.append(item.model_dump(mode="json"))
            elif isinstance(item, dict):
                out.append(dict(item))
        return out

    def list_artifacts(self) -> list[dict[str, Any]]:
        """Discover real JSON artifacts written by InferBench or TorchTrace on disk."""
        artifacts: list[dict[str, Any]] = []
        for directory in self.artifact_dirs:
            if not directory.exists() or not directory.is_dir():
                continue
            for file_path in sorted(directory.rglob("*.json")):
                if not file_path.is_file():
                    continue
                try:
                    stat = file_path.stat()
                    if stat.st_size > _MAX_ARTIFACT_BYTES or stat.st_size == 0:
                        continue
                    parsed = json.loads(file_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                artifacts.append(
                    {
                        "name": file_path.name,
                        "path": str(file_path),
                        "size_bytes": stat.st_size,
                        "modified_at": datetime.fromtimestamp(
                            stat.st_mtime, tz=timezone.utc
                        ).isoformat(),
                        "data": parsed,
                    }
                )
        return artifacts

    def capture_live_snapshot(self) -> dict[str, Any]:
        """Capture a live snapshot and annotate each stage of the telemetry pipeline."""
        t0 = time.perf_counter()
        proc = psutil.Process(os.getpid())
        mem_info = proc.memory_info()
        vmem = psutil.virtual_memory()
        memory = collect_memory_metrics()
        gpu_stats = collect_gpu_stats(use_nvml=True)
        samples = self._recent_samples()
        if not samples:
            # Ensure a real synchronous sample exists even before the background thread ticks.
            samples = [self._monitor._sample().model_dump(mode="json")]

        collect_ms = (time.perf_counter() - t0) * 1000.0
        now_iso = utc_now_iso()
        with self._lock:
            self._seq += 1
            seq = self._seq

        latest = samples[-1]
        artifact_count = sum(
            1
            for d in self.artifact_dirs
            if d.exists() and d.is_dir()
            for p in d.rglob("*.json")
            if p.is_file()
        )

        payload: dict[str, Any] = {
            "seq": seq,
            "timestamp": now_iso,
            "collect_ms": round(collect_ms, 3),
            "pid": os.getpid(),
            "interval_seconds": self.interval_seconds,
            "environment": self._env,
            "memory": memory.model_dump(mode="json"),
            "gpu_stats": [g.model_dump(mode="json") for g in gpu_stats],
            "system_samples": samples,
            "latest_sample": latest,
            "artifact_count": artifact_count,
        }

        serialized_bytes = len(json.dumps(payload).encode("utf-8"))
        payload["pipeline"] = {
            "seq": seq,
            "timestamp": now_iso,
            "stages": [
                {
                    "id": "os_probes",
                    "order": 1,
                    "title": "OS & Hardware Probes",
                    "source": "psutil + torch.cuda + pynvml",
                    "status": "active",
                    "summary": (
                        f"PID {os.getpid()} · RSS {mem_info.rss / (1024 * 1024):.1f} MB · "
                        f"Host free {vmem.available / (1024 * 1024):.0f} MB"
                    ),
                    "metrics": {
                        "pid": os.getpid(),
                        "rss_bytes": int(mem_info.rss),
                        "host_available_bytes": int(vmem.available),
                        "host_total_bytes": int(vmem.total),
                        "cuda_available": bool(self._env.get("cuda_available", False)),
                        "nvml_available": is_nvml_available(),
                    },
                },
                {
                    "id": "inferbench_collectors",
                    "order": 2,
                    "title": "InferBench Collectors",
                    "source": "SystemMonitor + collect_memory_metrics + collect_gpu_stats",
                    "status": "active",
                    "summary": (
                        f"{len(samples)} buffered samples · {len(gpu_stats)} GPU records · "
                        f"{collect_ms:.2f} ms capture"
                    ),
                    "metrics": {
                        "sample_count": len(samples),
                        "collect_ms": round(collect_ms, 3),
                        "process_cpu_percent": latest.get("process_cpu_percent"),
                        "system_cpu_percent": latest.get("system_cpu_percent"),
                        "peak_process_rss_mb": round(memory.peak_process_rss_mb, 2),
                        "gpu_records": len(gpu_stats),
                    },
                },
                {
                    "id": "transport",
                    "order": 3,
                    "title": "HTTP / SSE Transport",
                    "source": "WorkbenchServer (/api/telemetry/stream & /api/artifacts)",
                    "status": "active",
                    "summary": (
                        f"Seq #{seq} · {serialized_bytes} B JSON frame · "
                        f"{artifact_count} disk artifacts"
                    ),
                    "metrics": {
                        "seq": seq,
                        "payload_bytes": serialized_bytes,
                        "interval_seconds": self.interval_seconds,
                        "artifact_count": artifact_count,
                    },
                },
                {
                    "id": "dashboard_store",
                    "order": 4,
                    "title": "Workbench Portal Store",
                    "source": "App.tsx EventSource -> TelemetrySource -> Views",
                    "status": "active",
                    "summary": "Live state updates -> Monitoring / Pipeline / Benchmarking / Tracing",
                    "metrics": {
                        "expected_source_id": f"live:host:{os.getpid()}",
                        "buffered_samples": len(samples),
                        "discovered_artifacts": artifact_count,
                    },
                },
            ],
        }
        return payload


class WorkbenchServer:
    """Explicit opt-in HTTP + SSE server backing the InferBench Workbench frontend."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        interval_seconds: float = 0.5,
        artifact_dirs: Sequence[str | Path] = ("benchmark_results", "profile_output"),
        static_dir: str | Path | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.hub = LiveTelemetryHub(
            interval_seconds=interval_seconds,
            artifact_dirs=artifact_dirs,
        )
        self.static_dir = Path(static_dir).resolve() if static_dir is not None else None
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    @property
    def url(self) -> str:
        if self._httpd is not None:
            host, port = self._httpd.server_address[:2]
            host_str = host.decode("utf-8") if isinstance(host, bytes) else str(host)
            return f"http://{host_str}:{port}"
        return f"http://{self.host}:{self.port}"

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        hub = self.hub
        static_dir = self.static_dir
        stop_event = self._stop_event

        class _Handler(BaseHTTPRequestHandler):
            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self) -> None:
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.end_headers()

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path

                if path == "/api/health":
                    snap = hub.capture_live_snapshot()
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "pid": snap["pid"],
                            "library_version": snap["environment"].get("library_version"),
                            "sample_count": len(snap["system_samples"]),
                            "artifact_count": snap["artifact_count"],
                            "timestamp": snap["timestamp"],
                        },
                    )
                    return

                if path == "/api/telemetry/live":
                    self._send_json(200, hub.capture_live_snapshot())
                    return

                if path == "/api/artifacts":
                    self._send_json(200, {"artifacts": hub.list_artifacts()})
                    return

                if path == "/api/telemetry/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()

                    while not stop_event.is_set():
                        try:
                            snap = hub.capture_live_snapshot()
                            frame = f"event: telemetry\ndata: {json.dumps(snap)}\n\n".encode()
                            self.wfile.write(frame)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            break
                        if stop_event.wait(hub.interval_seconds):
                            break
                    return

                if static_dir is not None and static_dir.is_dir():
                    rel = path.lstrip("/") or "index.html"
                    candidate = (static_dir / rel).resolve()
                    if not candidate.is_relative_to(static_dir) or not candidate.is_file():
                        candidate = (static_dir / "index.html").resolve()
                    if candidate.is_file() and candidate.is_relative_to(static_dir):
                        mime, _ = mimetypes.guess_type(str(candidate))
                        data = candidate.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", mime or "application/octet-stream")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return

                self._send_json(404, {"error": f"Unknown endpoint: {path}"})

            def log_message(self, format: str, *args: object) -> None:
                return

        return _Handler

    def start(self) -> None:
        """Start background telemetry collection and the HTTP/SSE server."""
        if self._httpd is not None:
            return
        self._stop_event.clear()
        self.hub.start()
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            daemon=True,
            name="inferbench-workbench-server",
        )
        self._thread.start()
        logger.info("InferBench Workbench server listening at %s", self.url)

    def stop(self) -> None:
        """Stop the HTTP/SSE server and background SystemMonitor."""
        self._stop_event.set()
        if self._httpd is not None:
            with contextlib.suppress(Exception):
                self._httpd.shutdown()
                self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.hub.stop()

    def serve_forever(self) -> None:
        """Block until interrupted while serving live telemetry and artifacts."""
        self.start()
        try:
            while not self._stop_event.wait(0.5):
                pass
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def __enter__(self) -> WorkbenchServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
