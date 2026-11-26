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
| 1 | LLM layer and letter extraction | ✅ done |
| 2 | Ingestion and hybrid retrieval | ✅ done, awaiting review |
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

Phase 2 (knowledge base and `/ask`). The first ingest downloads two local models (~4.5 GB, BAAI/bge-m3 and bge-reranker-v2-m3) and runs them on Apple `mps`:

```bash
make fetch                       # official statute XML (AO, BGB, BetrKV) -> data/raw/
make ingest                      # chunk + embed into the default index section_1600 (~15 s)
make run
curl -H "X-User-Id: alice" -F "file=@data/synthetic/letters/letter_001.pdf" localhost:8000/letters/extract
curl -H "X-User-Id: alice" -H "Content-Type: application/json" localhost:8000/ask \
     -d '{"question": "Bis wann muss ich reagieren, und was passiert, wenn ich die Belege nicht schicke?", "letter_id": "<id from above>"}'
make check-reference             # acceptance check: the reference question, 3 languages x 4 runs
```

`X-User-Id` is a demo identity (no real auth, by design); every query is restricted to public chunks plus the caller's own in SQL.

> **Do not upload real letters yet.** PII masking arrives in Phase 5, and on the free tier Google may use submitted content.

`make help` lists all targets. Configuration is via environment variables; see [`.env.example`](.env.example).

## Architecture

_Diagram follows in Phase 6._ Current pieces:

- **API:** FastAPI (`src/letterlens/api`), `/health` for liveness, `/health/ready` checks Postgres, `POST /letters/extract` turns a PDF letter into a structured `Brief`.
- **LLM layer:** `src/letterlens/llm/client.py` is the only path to an LLM (Gemini via Pydantic AI, or local Ollama). It enforces a daily token budget, caches responses on disk, limits concurrency and requests per minute, retries transient errors with exponential backoff, and logs tokens/cost/latency to the `llm_calls` table. Prompts are versioned files in `prompts/`.
- **Knowledge base:** 20 documents (64 sections of AO, BGB and BetrKV) from the official XML at gesetze-im-internet.de, listed in [`data/sources.yaml`](data/sources.yaml). Hand-written chunkers (fixed, recursive, section-aware), bge-m3 embeddings (local) or Gemini embeddings, incremental ingestion by content hash.
- **Retrieval:** query rewriting (question → 1–3 formal German queries + its language) → for each query, pgvector HNSW search and Postgres full-text search, both filtered by owner in SQL → Reciprocal Rank Fusion (hand-written) → cross-encoder re-ranking (bge-reranker-v2-m3) → top 6, round-robin per information need.
- **Answers:** grounded in the retrieved excerpts only; the model cites excerpt numbers and the server renders `[source, S. page, § section]` labels, dropping invented numbers. Unsupported parts are answered with "Dazu enthalten die Quellen keine Angaben."
- **Database:** PostgreSQL 17 with `pgvector`. Plain SQL migrations in `migrations/`, applied in order and checksummed.
- **UI:** Streamlit (`src/letterlens/ui`), placeholder for now.
- **CI:** GitHub Actions runs ruff, mypy, migrations and pytest against a pgvector service container.

Design decisions are recorded as ADRs in [`docs/decisions/`](docs/decisions/).

## Data protection

LetterLens is designed with DSGVO in mind. Only masked text and synthetic letters are sent to cloud LLM providers. On free tiers, providers may use submitted content to improve their services. An **offline mode** (Ollama + local embeddings) that sends nothing outside the machine is planned for Phase 6.

## Results

### Reference question (Phase 2 acceptance)

*"Bis wann muss ich reagieren, und was passiert, wenn ich die Belege nicht schicke?"* about the synthetic Finanzamt Mainz letter, asked in German, English and Persian, 4 runs each (`make check-reference`). A run passes if § 162 AO (2) is in the retrieved context, the answer cites § 162 AO, and it states the deadline 15.12.2026.

| configuration | passed |
|---|---|
| `section_800`, no query rewriting | not run formally: in spot checks § 162 AO was not in the top results for the German question |
| `section_800` + query rewriting | 1 / 9 (German only; § 162's general rule sat in a small chunk that lost to its special cases) |
| `section_1600` + rewriting + per-need round-robin (final) | **11 / 12** (de 4/4, en 4/4, fa 3/4) |

Example answer (English question): *"According to your letter from Finanzamt Mainz, you must submit the requested receipts (Belege) by December 15, 2026. If you fail to provide sufficient clarification or violate your duty to cooperate, the tax office must estimate the taxation bases [ao_schaetzung, § 162 AO]."*

What did not work at first, and why: the question shares no words with the statute ("Belege nicht schicken" vs. "Mitwirkungspflicht", "schätzen"), so full-text search found nothing and the cross-encoder scored § 162 at 0.04. LLM query decomposition with concept hints fixed retrieval; larger section chunks kept § 162's general rule together; an explicit answer language stopped the model from answering English and Persian questions in German. One question is not an evaluation: the golden dataset and the chunker × size × reranker × embedder grid follow in Phase 3.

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
