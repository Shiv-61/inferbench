# Backend Integrations

## 1. PyTorch (`pytorch`)

Supports live `nn.Module` / callable instances and serialized TorchScript or module files:

- Runs under `torch.inference_mode()` and `model.eval()`.
- Synchronizes CUDA before and after timed inference when using a CUDA device.
- Supports explicit `fp32`, `fp16`, and `bf16` autocast precision.
- Uses `GenericCallableAdapter` for tensor models and `TextGenerationAdapter` for models with `.generate()` + tokenizer.

## 2. Hugging Face Transformers (`transformers`)

Requires `pip install "inferbench[transformers]"`.

- Defaults to `local_files_only=True` (`allow_download=False`) so remote weights are never downloaded without explicit consent.
- Supports `revision`, `device_map`, `precision`, and `TextIteratorStreamer` streaming (`stream=True`) for TTFT and ITL measurement.

## 3. vLLM (`vllm`)

Requires `pip install "inferbench[vllm]"`.

- Lazy-imports `vllm` only when `load()` is invoked.
- Supports `SamplingParams`, batched generation (`generate_batch`), exact prompt/output token counts, and GPU memory metadata.

## 4. OpenAI-Compatible HTTP API (`openai_api`)

Works with OpenAI, vLLM OpenAI server, TGI, Ollama, LiteLLM, and any `/chat/completions` compatible endpoint.

- Reads API keys from `api_key` (`SecretStr`) or `api_key_env` (default `OPENAI_API_KEY`). Secrets are redacted in logs and serialized configs.
- Uses `httpx.Client` and `httpx.AsyncClient` with connection pooling, per-request timeouts, bounded retries for transient errors (`429`, `5xx`, timeouts, connect errors), and SSE streaming for real TTFT/ITL metrics.
