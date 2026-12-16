"""Integration tests for LLM inference benchmarking (Transformers, OpenAI API, streaming, concurrency)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from inferbench import Benchmark
from inferbench.backends.openai_api import OpenAICompatibleBackend
from inferbench.benchmarking.comparison import BenchmarkComparison
from inferbench.core.config import BackendConfig
from inferbench.core.interfaces import InferenceRequest


def _create_local_tiny_gpt2(model_dir: Path) -> Path:
    tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=128,
        n_embd=64,
        n_layer=2,
        n_head=2,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = GPT2LMHeadModel(config)
    tokenizer.save_pretrained(model_dir)
    model.save_pretrained(model_dir)
    return model_dir


def test_real_local_transformers_non_streaming_and_streaming(tmp_path: Path) -> None:
    model_dir = _create_local_tiny_gpt2(tmp_path / "tiny_gpt2")

    bm_sync = Benchmark(
        backend="transformers",
        model=str(model_dir),
        device="cpu",
        precision="fp32",
        warmup_iterations=1,
        measurement_iterations=3,
        max_tokens=8,
        stream=False,
    )
    res_sync = bm_sync.run(["Neural networks learn"])
    assert res_sync.throughput.completed_requests == 3
    assert res_sync.throughput.failed_requests == 0
    assert res_sync.tokens.total_input_tokens > 0
    assert res_sync.tokens.total_output_tokens > 0
    assert res_sync.tokens.any_estimated is False
    assert res_sync.tokens.token_sources == ["measured"]
    # Non-streaming must not fabricate TTFT
    assert res_sync.latency.ttft is None

    bm_stream = Benchmark(
        backend="transformers",
        model=str(model_dir),
        device="cpu",
        precision="fp32",
        warmup_iterations=1,
        measurement_iterations=3,
        max_tokens=8,
        stream=True,
    )
    res_stream = bm_stream.run(["Neural networks learn"])
    assert res_stream.throughput.completed_requests == 3
    assert res_stream.latency.ttft is not None and res_stream.latency.ttft.mean_ms > 0.0
    assert res_stream.latency.tpot is not None
    if res_stream.latency.itl is not None:
        assert res_stream.latency.itl.count >= 1
    assert res_stream.tokens.token_sources == ["measured"]

    # Compare non-streaming vs streaming and export JSON + HTML
    comp = res_sync.compare(res_stream)
    comp_json = comp.save(tmp_path / "cmp.json", format="json")
    comp_html = comp.save(tmp_path / "cmp.html", format="html")
    assert json.loads(comp_json.read_text(encoding="utf-8"))["baseline_backend"] == "transformers"
    assert "InferBench Comparison Report" in comp_html.read_text(encoding="utf-8")


async def test_streaming_ignores_empty_and_metadata_chunks_for_ttft() -> None:
    import asyncio

    class _SSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            await asyncio.sleep(0.03)
            yield b'data: {"choices":[{"delta":{"content":""}}]}\n\n'
            yield b'data: {"choices":[{"delta":{"content":null}}]}\n\n'
            yield b'data: {"choices":[{"delta":{"content":"First"}}]}\n\n'
            await asyncio.sleep(0.01)
            yield b'data: {"choices":[{"delta":{"content":" Second"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
            yield b"data: [DONE]\n\n"

    # First 3 SSE chunks have no generated token content; 4th chunk is the first real token.
    async def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=_SSEStream()
        )

    cfg = BackendConfig(
        backend="openai_api",
        model="gpt-mock",
        base_url="http://localhost:8000/v1",
        stream=True,
    )
    backend = OpenAICompatibleBackend(cfg, async_transport=httpx.MockTransport(_handler))
    backend.load()
    resp = await backend.generate_async(InferenceRequest(prompt="test", stream=True))
    assert resp.text == "First Second"
    # TTFT must reflect waiting past the 30ms metadata/empty chunks!
    assert resp.ttft_ms is not None and resp.ttft_ms >= 25.0
    assert len(resp.itl_ms) == 1
    assert resp.token_source == "provider_reported"
    await backend.aclose()
    backend.unload()


def test_openai_api_concurrency_levels_1_5_10_and_comparison(tmp_path: Path) -> None:
    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            msg = body["messages"][0]["content"]
            if msg == "fail":
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"bad request")
                return
            time.sleep(0.01)
            payload = json.dumps(
                {
                    "id": "1",
                    "model": "local-api",
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 2},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}/v1"

    try:
        results = []
        for conc in (1, 5, 10):
            bm = Benchmark(
                backend="openai_api",
                model="local-api",
                base_url=base_url,
                warmup_iterations=1,
                measurement_iterations=10,
                concurrency=conc,
                collect_system_metrics=False,
            )
            res = bm.run(["hello", "world"])
            assert res.throughput.completed_requests == 10
            assert res.throughput.failed_requests == 0
            assert res.throughput.wall_time_seconds > 0.0
            assert res.tokens.token_sources == ["provider_reported"]
            results.append(res)

        multi = BenchmarkComparison(results)
        j_path = multi.save(tmp_path / "multi.json", format="json")
        h_path = multi.save(tmp_path / "multi.html", format="html")
        assert len(json.loads(j_path.read_text(encoding="utf-8"))["runs"]) == 3
        assert "InferBench Multi-Run Comparison" in h_path.read_text(encoding="utf-8")

        # Equivalence warning check when model differs
        other = results[0].model_copy(update={"model": "different-model"})
        cmp_warn = results[0].compare(other)
        assert any("Model differs" in w for w in cmp_warn.equivalence_warnings)
    finally:
        server.shutdown()
        server.server_close()
