# CLAUDE.md — LetterLens

Full spec: `PROJECT_SPEC.md` (source of truth). The project is called **LetterLens**; the Python package is `letterlens` (the spec's `amtsbrief` names map to it).

## Working rules (condensed from spec §1)

1. **Phase by phase.** Never start a phase before the owner approved the previous one. At phase start, restate the plan briefly; ask for "go" if anything is ambiguous.
2. **End of every phase:** run all tests + the phase's acceptance checks and report honestly → update `README.md` (+ ADR in `docs/decisions/` for real decisions) → write `notes/phase-N.md` **in Persian** (format: spec §9) → explain in Persian in chat → wait for approval.
3. **Owner** is an experienced backend engineer, new to LLM tooling. Don't explain Docker/Postgres/FastAPI basics; do explain every LLM concept and non-obvious design choice.
4. **Core mechanisms by hand** (chunking, hybrid retrieval, RRF, eval metrics) in plain readable Python. Frameworks only where they add value (Pydantic AI, LangGraph, MCP SDK, Presidio, Langfuse).
5. **Check current official docs** before using LangGraph, Pydantic AI, `mcp`, Langfuse, `google-genai`, Presidio. Pin exact versions (`uv add --bounds exact`). Never invent model IDs; they live in config only.
6. **Claude never runs `git commit` (or push).** The owner commits. When work is ready, list the files to stage and propose small Conventional Commit messages in English (`feat(retrieval): add RRF fusion`), then ask the owner to commit. Never suggest committing secrets, `.env`, real personal documents, or PDFs without a confirmed licence.
7. **Ask when unsure**; propose alternatives instead of silently deviating.
8. **Cost:** every paid API call goes through the shared LLM client (token/cost logging, `DAILY_TOKEN_BUDGET`). Eval runs use the response cache.

## Commands

```
make setup      # uv sync + create .env from .env.example
make up         # Postgres 17 + pgvector (docker compose, waits for healthy)
make migrate    # apply migrations/*.sql (tracked in schema_migrations, checksummed)
make test       # pytest -m "not llm"   (db tests skip locally if Postgres is down; fail in CI)
make test-llm   # opt-in tests that call real LLMs
make lint       # ruff check + ruff format --check + mypy
make fmt        # auto-fix
make run        # API on :8000 (uvicorn --reload)
make ui         # Streamlit on :8501
make letters    # regenerate data/synthetic/letters (seeded)
make eval-extraction  # extraction accuracy gemini vs ollama -> eval/results/extraction.md
make fetch      # download confirmed sources (data/sources.yaml) -> data/raw/
make ingest INDEX=section_1600   # chunk + embed (incremental); `_gemini` suffix = Gemini embeddings
make check-reference  # Phase 2 acceptance: reference question x 3 languages x 4 runs (real LLM)
```

## Where things live

- `src/letterlens/config.py` — all settings (pydantic-settings, env/.env). Add new settings here **and** in `.env.example`.
- `src/letterlens/db/` — psycopg helpers; `db/migrate.py` is the migration runner. Migrations are immutable once applied: add a new numbered file.
- `src/letterlens/api/main.py` — FastAPI app factory; `/health` (liveness), `/health/ready` (DB).
- `src/letterlens/ui/app.py` — Streamlit.
- `src/letterlens/llm/client.py` — **the only way to call an LLM**: budget guard, cache, concurrency + RPM pacing, retry/backoff, usage logging (`llm_calls` table). `pricing.py` reads `llm_prices.toml`.
- `src/letterlens/prompts.py` — loads `prompts/<name>.v<N>.md`; prompt tag + text hash are part of the cache key.
- `src/letterlens/letters/` — `Brief` model (`models.py`), `extraction.py`, hand-written metrics (`evaluation.py`). `api/letters.py` = `POST /letters/extract`; `api/errors.py` maps errors to HTTP codes.
- `src/letterlens/ingestion/pdf.py` — PDF → text (PyMuPDF).
- `src/letterlens/llm/guard.py` — `CallGuard`: budget, pacing, retry, usage logging for chat **and** embedding calls.
- `src/letterlens/ingestion/` — `sources.py` (sources.yaml), `documents.py` (statute XML + PDF loaders, cleaning), `chunkers.py` (Fixed/Recursive/Section), `embedders.py` (bge-m3 local, Gemini), `store.py` (SQL), `pipeline.py` (incremental), `__main__.py` (CLI).
- `src/letterlens/retrieval/` — `search.py` (vector + FTS, owner filter in SQL), `fusion.py` (RRF), `reranker.py` (cross-encoder), `retriever.py` (multi-query, round-robin top-n).
- `src/letterlens/generation/answer.py` — query rewrite, grounded answer, citation numbers → labels. `api/ask.py` = `POST /ask`, `GET /chunks/{id}`; `api/deps.py` = `X-User-Id` + lazily created services.
- Local models are public; `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` is set in code (a stale HF token on the machine breaks downloads).
- `scripts/generate_letters.py`, `scripts/run_eval.py`; tests use `tests/fakes.py` (Pydantic AI `FunctionModel`, no network).
- Other subpackages (`agent`, `mcp_server`, `guardrails`, `security`, `observability`) are filled in their phases.
- `prompts/` versioned prompt files (`name.vN.md`) — never inline long prompts.
- `tests/unit` (no network, no DB), `tests/integration` (marker `db`), `tests/security`. Marker `llm` = real API calls, opt-in.
- `notes/` (Persian learning notes) and `outbox/`, `data/raw/` are gitignored.

## Conventions

Type hints everywhere; Pydantic models at every boundary. Unit tests never hit the network. Provider errors become clear API errors (no stack traces to the UI). Disclaimer "general information, not legal or tax advice" must stay visible in UI and README.
