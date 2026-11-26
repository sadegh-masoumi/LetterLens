# ADR 0002: LLM layer and letter extraction

- **Status:** accepted
- **Date:** 2026-11-26

## Context

Phase 1 needs one way to call LLMs (Gemini in the cloud, Ollama locally), returning validated structured data, while staying inside the Gemini free tier and a daily token budget.

## Decisions

1. **Models (from the official model list, 2026-11-26).** Dev/extraction: `gemini-3.5-flash-lite` (stable, Flash-Lite class). Eval and judge: `gemini-3.8-flash` (stable, Flash class). Local: `qwen2.5:14b` via Ollama (9 GB; leaves room on a 24 GB Mac for the embedder and reranker in Phase 2). Model IDs live only in `.env`/`.env.example`; code defaults are empty.
2. **Pydantic AI `NativeOutput`.** The output schema is sent as the provider's JSON-schema mode (Gemini `response_schema`, Ollama `response_format`). The alternative, tool-call output, costs an extra tool definition per request and some small models call tools unreliably. Pydantic AI validates the JSON against `Brief` and re-asks the model once on validation errors (`retries=1`).
3. **One retry policy.** SDK-level retries are switched off (`max_retries=0`); `LLMClient` retries only transient errors (429, 5xx, unavailable, connection/timeouts) with exponential backoff and full jitter, honouring `Retry-After`. Auth errors, unknown models and exhausted daily quotas fail fast.
4. **Rate limiting.** A semaphore (`LLM_MAX_CONCURRENCY`) plus strict request spacing (`GEMINI_RPM`, default 10). The free-tier per-model limits are only shown in AI Studio, so the default is conservative and configurable.
5. **Budget and usage.** Every real call writes a row to `llm_calls` (tokens, cost, latency, attempts, prompt tag). The guard refuses a call when today's (UTC) tokens are at or above `DAILY_TOKEN_BUDGET`. A single call can overshoot the budget by its own size; that is acceptable for a guard against runaway loops. If Postgres is unreachable, the API fails closed (no budget = no call).
6. **Cost.** Prices per model are config (`llm_prices.toml`), never guessed: unknown models log `cost_usd = NULL`. We use the free tier, so cost is a paid-tier equivalent.
7. **Response cache.** On-disk JSON, keyed by model + prompt tag + prompt text hash + output schema + input. It stores the original tokens and latency so cached eval runs still report real numbers. Enabled for eval, off for the API by default.
8. **Ground truth adds `aktion_typ`.** The spec's `aktion` is free text and cannot be scored by exact match. We added an enum `aktion_typ` (`unterlagen_einreichen | zahlung | zustimmung | keine`) that is scored exactly; free-text quality goes to the LLM judge in Phase 3. It will also drive which action the agent proposes in Phase 4.
9. **Synthetic letters are committed.** 30 PDFs + JSON (272 KB) generated deterministically (`invariant=1`, seeded Faker), each with a footer saying it is a synthetic test document. The zero-width-character attack needs a TrueType font with a U+200B glyph (Arial Unicode on macOS); other machines can verify but not regenerate that one letter byte-for-byte.

## Consequences

- Real letters must not be uploaded before Phase 5 (no PII masking yet); free-tier content may be used by Google.
- The outside-page attack is already neutralised by PyMuPDF's default page-box clipping; Phase 5 must still *detect* it (span positions) rather than rely on that default.
