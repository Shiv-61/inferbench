"""Executable example: real local Hugging Face Transformers LLM benchmarking.

Uses --model if provided, or saves a tiny local GPT2LMHeadModel paired with the
locally cached gpt2 tokenizer into a temporary directory so no downloads are required.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from inferbench import Benchmark


def _build_tiny_local_model(target_dir: Path) -> Path:
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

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
    tokenizer.save_pretrained(target_dir)
    model.save_pretrained(target_dir)
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="InferBench local Transformers LLM benchmark")
    parser.add_argument("--model", default=None, help="Local path or Hugging Face model ID.")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()

    prompts = [
        "Machine learning inference latency depends on",
        "Attention mechanisms allow sequence models to",
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        model_ref = args.model or str(_build_tiny_local_model(Path(tmp_dir) / "tiny-gpt2"))

        bm_stream = Benchmark(
            backend="transformers",
            model=model_ref,
            device="cpu",
            precision="fp32",
            warmup_iterations=1,
            measurement_iterations=4,
            max_tokens=args.max_tokens,
            stream=True,
            allow_download=args.allow_download,
        )
        res_stream = bm_stream.run(prompts)
        print("=== Streaming Transformers Benchmark ===")
        print(res_stream.report(format="text"))
        print(f"Token sources: {res_stream.tokens.token_sources}")


if __name__ == "__main__":
    main()
