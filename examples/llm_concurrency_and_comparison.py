"""Executable example: LLM concurrency sweep (1, 5, 10) and JSON/HTML comparison."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from inferbench import Benchmark
from inferbench.benchmarking.comparison import BenchmarkComparison


class _StreamingOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        is_stream = bool(body.get("stream", False))

        if not is_stream:
            resp = json.dumps(
                {
                    "id": "chatcmpl-local",
                    "model": body.get("model", "local-llm"),
                    "choices": [
                        {
                            "message": {"content": "Hello from local server."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},  # metadata-only chunk
            {"choices": [{"delta": {"content": ""}}]},  # empty chunk
            {"choices": [{"delta": {"content": "Token1 "}}]},
            {"choices": [{"delta": {"content": "Token2 "}}]},
            {"choices": [{"delta": {"content": "Token3"}}]},
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            },
        ]
        for ev in events:
            time.sleep(0.005)
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    server = HTTPServer(("127.0.0.1", 0), _StreamingOpenAIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"

    try:
        runs = []
        for conc in (1, 5, 10):
            bm = Benchmark(
                backend="openai_api",
                model="local-llm",
                base_url=base_url,
                warmup_iterations=1,
                measurement_iterations=10,
                concurrency=conc,
                stream=True,
                max_tokens=16,
            )
            res = bm.run(["Explain KV caching."])
            runs.append(res)
            print(
                f"concurrency={conc:<2} | completed={res.throughput.completed_requests} "
                f"failed={res.throughput.failed_requests} | rps={res.throughput.requests_per_second:.2f} "
                f"| mean={res.latency.mean_ms:.2f}ms | ttft={res.latency.ttft.mean_ms if res.latency.ttft else 0:.2f}ms"
            )

        comp = BenchmarkComparison(runs)
        out_dir = Path("benchmark_results")
        json_path = comp.save(out_dir / "llm_comparison.json", format="json")
        html_path = comp.save(out_dir / "llm_comparison.html", format="html")
        print("\n" + comp.format_summary())
        print(f"\nSaved JSON comparison: {json_path}")
        print(f"Saved HTML comparison: {html_path}")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
