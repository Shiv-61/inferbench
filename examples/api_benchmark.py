"""Executable example: benchmarking an OpenAI-compatible HTTP endpoint.

Runs against a user-supplied --base-url, or starts a temporary local mock HTTP server
when --demo is set (default when no API key is configured) so the script runs offline.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from inferbench import Benchmark


class _DemoOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        payload = json.dumps(
            {
                "id": "chatcmpl-demo",
                "model": "demo-model",
                "choices": [{"message": {"content": "Demo response."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="InferBench OpenAI-compatible API example")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default="demo-model")
    args = parser.parse_args()

    server: HTTPServer | None = None
    base_url = args.base_url
    if base_url is None and not os.environ.get("OPENAI_API_KEY"):
        server = HTTPServer(("127.0.0.1", 0), _DemoOpenAIHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}/v1"

    try:
        benchmark = Benchmark(
            backend="openai_api",
            model=args.model,
            base_url=base_url,
            warmup_iterations=2,
            measurement_iterations=10,
        )
        results = benchmark.run(
            prompts=["Explain neural networks.", "Explain attention mechanisms."],
            concurrency=4,
            max_tokens=64,
        )
        print(results.report(format="text"))
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
