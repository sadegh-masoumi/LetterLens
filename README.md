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
| 0 | Foundation (repo, config, API, DB, CI) | ✅ done, awaiting review |
| 1 | LLM layer and letter extraction | ⏳ |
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

`make help` lists all targets. Configuration is via environment variables; see [`.env.example`](.env.example).

## Architecture

_Diagram follows in Phase 6._ Current pieces:

- **API:** FastAPI (`src/letterlens/api`), `/health` for liveness, `/health/ready` checks Postgres.
- **Database:** PostgreSQL 17 with `pgvector`. Plain SQL migrations in `migrations/`, applied in order and checksummed.
- **UI:** Streamlit (`src/letterlens/ui`), placeholder for now.
- **CI:** GitHub Actions runs ruff, mypy, migrations and pytest against a pgvector service container.

Design decisions are recorded as ADRs in [`docs/decisions/`](docs/decisions/).

## Data protection

LetterLens is designed with DSGVO in mind. Only masked text and synthetic letters are sent to cloud LLM providers. On free tiers, providers may use submitted content to improve their services. An **offline mode** (Ollama + local embeddings) that sends nothing outside the machine is planned for Phase 6.

## Results

_Extraction, retrieval and security results tables are added in Phases 1–5._
