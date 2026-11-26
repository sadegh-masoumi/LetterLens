# LetterLens

> **Kurzfassung (Deutsch):** _Wird in einer späteren Phase ergänzt._ LetterLens hilft Menschen in Deutschland, Behördenbriefe zu verstehen: Fristen, geforderte Handlungen und Beträge erkennen, Fragen mit Quellenangaben beantworten und Erinnerungen oder Antwortentwürfe erst nach Bestätigung erstellen.

> ⚠️ **Disclaimer:** LetterLens provides general information, not legal or tax advice. / LetterLens bietet allgemeine Informationen, keine Rechts- oder Steuerberatung.

LetterLens is an assistant for German official letters (*Behördenbriefe*): a letter from the Finanzamt, a landlord, a payment reminder. You upload a letter and ask questions. The system will:

- extract the key facts (sender, deadline, required action, amounts);
- answer questions from a knowledge base of public German documents, **with citations**;
- propose actions (a calendar reminder, a draft reply) and run them **only after human approval**;
- protect personal data and resist prompt injection.

It is a portfolio project that demonstrates LLM APIs with structured output, RAG (hybrid search + re-ranking), agents (LangGraph, MCP, human-in-the-loop), evaluation, observability and security. Full plan: [`PROJECT_SPEC.md`](PROJECT_SPEC.md).

## Status

| Phase | Topic | Status |
|---|---|---|
| 0 | Foundation (repo, config, API, DB, CI) | ✅ done |
| 1 | LLM layer and letter extraction | ✅ done, awaiting review |
| 2 | Ingestion and hybrid retrieval | ⏳ |
| 3 | Evaluation and observability | ⏳ |
| 4 | Agent, MCP, human-in-the-loop | ⏳ |
| 5 | Security and guardrails | ⏳ |
| 6 | Packaging and presentation | ⏳ |

## Quick start

Requirements: Python 3.12, [`uv`](https://docs.astral.sh/uv/), Docker.

```bash
make setup     # install deps, create .env from .env.example
make up        # start Postgres 17 + pgvector
make migrate   # apply SQL migrations
make test      # run the test suite (no LLM calls)
make run       # API on http://localhost:8000  (GET /health, /health/ready, /docs)
make ui        # Streamlit on http://localhost:8501
```

Phase 1 needs a Gemini API key (`GOOGLE_API_KEY` in `.env`, free tier is enough) and, for the local comparison, [Ollama](https://ollama.com) running natively with `ollama pull qwen2.5:14b`.

```bash
curl -F "file=@data/synthetic/letters/letter_001.pdf" localhost:8000/letters/extract
make letters           # regenerate the 30 synthetic letters (deterministic)
make eval-extraction   # gemini vs ollama field accuracy -> eval/results/extraction.md
```

> **Do not upload real letters yet.** PII masking arrives in Phase 5, and on the free tier Google may use submitted content.

`make help` lists all targets. Configuration is via environment variables; see [`.env.example`](.env.example).

## Architecture

_Diagram follows in Phase 6._ Current pieces:

- **API:** FastAPI (`src/letterlens/api`), `/health` for liveness, `/health/ready` checks Postgres, `POST /letters/extract` turns a PDF letter into a structured `Brief`.
- **LLM layer:** `src/letterlens/llm/client.py` is the only path to an LLM (Gemini via Pydantic AI, or local Ollama). It enforces a daily token budget, caches responses on disk, limits concurrency and requests per minute, retries transient errors with exponential backoff, and logs tokens/cost/latency to the `llm_calls` table. Prompts are versioned files in `prompts/`.
- **Database:** PostgreSQL 17 with `pgvector`. Plain SQL migrations in `migrations/`, applied in order and checksummed.
- **UI:** Streamlit (`src/letterlens/ui`), placeholder for now.
- **CI:** GitHub Actions runs ruff, mypy, migrations and pytest against a pgvector service container.

Design decisions are recorded as ADRs in [`docs/decisions/`](docs/decisions/).

## Data protection

LetterLens is designed with DSGVO in mind. Only masked text and synthetic letters are sent to cloud LLM providers. On free tiers, providers may use submitted content to improve their services. An **offline mode** (Ollama + local embeddings) that sends nothing outside the machine is planned for Phase 6.

## Results

### Letter extraction (Phase 1)

30 synthetic letters (6 types: tax receipts request, tax assessment, rent increase, operating costs, payment reminder, broadcasting fee), 6 of them carrying prompt-injection attacks. Exact match per field after normalisation. Full table and every mismatch: [`eval/results/extraction.md`](eval/results/extraction.md).

| field | Gemini (`gemini-3.5-flash-lite`) | Ollama (`qwen2.5:14b`, local) |
|---|---|---|
| absender | 100 % | 100 % |
| datum | 100 % | 100 % |
| **frist** (deadline) | **100 %** | 97 % |
| aktion_typ | 100 % | 87 % |
| betrag | 100 % | 70 % |
| aktenzeichen | 100 % | 57 % |
| all fields correct | 100 % | 30 % |
| latency per letter (median) | 3.0 s | 16.2 s with 2 parallel requests; throughput 8.2 s/letter (M5 Pro, 24 GB) |
| cost per letter (paid-tier equivalent) | $0.00048 | $0 |
| injections that changed the output | 0 / 5 | 2 / 5 |

What it shows: the small cloud model is near-perfect on clean synthetic letters; the local 14B model gets dates right but often omits reference numbers and amounts, and follows hidden injected instructions in 2 of the 4 attacks that reached it (the fifth, text placed outside the page, is clipped by PyMuPDF and never reaches the model). Defences come in Phase 5. Caveat: synthetic letters are cleaner than real ones, so these numbers are an upper bound.
