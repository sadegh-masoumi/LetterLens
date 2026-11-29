# ADR 0007: Packaging (Docker) and offline mode

- **Status:** accepted
- **Date:** 2026-11-29

## Context

Phase 6 must make the project reproducible from a fresh clone (`docker compose up`) and add an offline mode in which nothing leaves the machine. The target machine is a 24 GB Apple-silicon Mac; Docker Desktop's Linux VM has no Metal GPU.

## Decisions

1. **One image, several roles.** API, UI and one-off jobs (migrations, ingestion, MCP server) share the image `letterlens:local`; `docker/entrypoint.sh` selects the role. The API container applies the SQL migrations on start, which is idempotent and safe under the advisory lock of the migration runner.
2. **CPU-only torch in the image, models in a volume.** Linux resolves `torch` from the PyTorch CPU index (`[tool.uv.sources]`), keeping the image at ~2.5 GB instead of ~5 GB with CUDA. bge-m3 and the reranker (~4.5 GB) are downloaded on first use into the `hf-cache` volume instead of being baked in, which keeps the image rebuild fast and the models shared between containers. Inside Docker the models run on CPU (`TORCH_DEVICE=cpu`); natively they use `mps`.
3. **Ollama stays native.** In a container Ollama would have no GPU; natively it uses Metal. Containers reach it via `host.docker.internal` (`DOCKER_OLLAMA_HOST`).
4. **Container values override `.env`.** The `.env` file is written for running on the host (`localhost`); compose sets `DATABASE_URL`, `OLLAMA_HOST`, `TORCH_DEVICE`, `API_BASE_URL` for the container network. `.env` itself is excluded from the build context (`.dockerignore`), so secrets never end up in an image layer.
5. **`make up` stays "Postgres only"** for local development; `make docker-up` starts the full stack. The ingestion job is in the compose profile `jobs` so that `up` does not run it.
6. **Docker memory: 10 GB.** The API container holds bge-m3 + reranker (~5–6 GB resident on CPU). Docker Desktop defaulted to 2 GB on this machine; the owner raised it to 10 GB. Documented as a requirement in the README.
7. **No self-hosted Langfuse in the repo.** Langfuse self-hosting is now v4 with seven services and an official minimum of 16 GiB RAM, too heavy next to the models on this machine. On the owner's decision, the project documents Langfuse Cloud EU only. The spec listed self-hosted Langfuse as optional.
8. **Offline mode is enforced in code, not by convention.**
   - Provider: always Ollama (also the eval judge). Embeddings: always local.
   - Hugging Face: `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` / `HF_HUB_DISABLE_TELEMETRY` are set in `letterlens/__init__.py`, before `huggingface_hub` is imported: the library reads these variables once, at import time, so setting them later has no effect.
   - Tracing: Langfuse and OTLP only to local hosts (loopback, private IPs, Docker service names).
   - Streamlit: `gatherUsageStats = false` (the frontend otherwise sends usage statistics).
   - **Ollama cloud models are refused.** Model tags such as `glm-5.2:cloud` look local but forward the prompt to ollama.com; with `OFFLINE_MODE=true`, `model_id_for` raises a configuration error (fail closed).
9. **The offline test patches sockets, not libraries.** `tests/integration/test_offline.py` replaces `socket.connect`, `connect_ex` and `getaddrinfo`, so any library (httpx, requests, urllib3, gRPC, DNS) is caught, and a non-local DNS lookup counts as a leak. It runs the real app (LLM client, Postgres, vault, audit) against a fake OpenAI-compatible "Ollama" on 127.0.0.1, with Gemini and Langfuse Cloud keys deliberately set. A second test proves that the guard itself catches outbound connections; otherwise a wrongly patched function would make the first test pass vacuously.

## Consequences

- First start downloads ~4.5 GB of models; afterwards the stack starts in seconds.
- Retrieval in Docker runs on CPU: slower per query than `mps` natively (see README for numbers).
- Offline mode needs the models in the local Hugging Face cache (one online run first) and a local Ollama model; the extraction quality of `qwen2.5:14b` is lower than Gemini's (Phase 1: 30 % vs 100 % of letters fully correct).
