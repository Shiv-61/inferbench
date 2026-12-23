# InferBench Workbench

A standalone web UI for **InferBench + TorchTrace**. It displays only **real monitoring values** streamed from a live InferBench server (`inferbench serve`) and real InferBench JSON artifacts (from disk or user import)—never pre-loaded default or synthetic demo numbers.

The workbench has four linked views:

- **Data Pipeline** — live end-to-end visualization of how metrics move from OS/hardware probes (`psutil`, `torch.cuda`, `pynvml`) → InferBench collectors (`SystemMonitor`, `collect_memory_metrics`, `collect_gpu_stats`) → `WorkbenchServer` HTTP/SSE transport → portal store & charts, with click-to-inspect stage JSON payloads.
- **Monitoring** — live host CPU, process RSS, CUDA memory, GPU telemetry, and capture environment from live SSE telemetry, `BenchmarkResult.system_samples`, and `ProfileResult.system_samples`.
- **Benchmarking** — sweep comparisons (`BenchmarkComparison` JSON) and single-run inspection (`BenchmarkResult` JSON).
- **Tracing** — TorchTrace `ProfileResult` analysis and canvas-rendered Chrome Trace timeline.

## Quick start (Live Real Monitoring + Portal)

Terminal 1 — start the live InferBench telemetry & artifact server:

```bash
inferbench serve --port 8765
```

Terminal 2 — start the Vite dev server (or open `http://127.0.0.1:8765` directly after building `frontend/dist`):

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173 (proxies /api -> 127.0.0.1:8765)
```

Production build:

```bash
cd frontend
npm run build      # type-check + bundle into frontend/dist
```

Once built, `inferbench serve` automatically serves `frontend/dist` at `http://127.0.0.1:8765` alongside `/api/telemetry/live`, `/api/telemetry/stream`, and `/api/artifacts`.
