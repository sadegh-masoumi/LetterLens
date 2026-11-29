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
| 2 | Ingestion and hybrid retrieval | ✅ done |
| 3 | Evaluation and observability | ✅ done (golden set review pending) |
| 4 | Agent, MCP, human-in-the-loop | ✅ done |
| 5 | Security and guardrails | ✅ done, awaiting review |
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

Phase 4 (agent, MCP, human approval):

```bash
make run                         # API (the agent uses an in-process MCP server by default)
make ui                          # Streamlit: upload, chat, sources, approval cards
make mcp                         # optional: standalone MCP server on :8001/mcp (set MCP_URL to use it)
```

The agent proposes actions (calendar reminder, draft reply) and executes them only after you click *Approve*; files land in `outbox/<user>/`.

> **Prefer synthetic letters.** Personal data is masked before LLM calls (Phase 5), but masking is a risk reduction, not a guarantee (see [`SECURITY.md`](SECURITY.md)); on the Gemini free tier Google may use submitted content.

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

- **Agent:** a LangGraph graph `guard_input → understand_letter → agent ⇄ tools → propose_action → human_approval (interrupt) → execute_action → compose_answer → guard_output`, checkpointed in Postgres (a pending approval survives an API restart). The `agent` node is a Pydantic AI agent whose knowledge tools come **through an MCP client**; side-effect tools are never given to the LLM: it can only propose them.
- **MCP server:** official `mcp` SDK (`MCPServer`, formerly FastMCP) with `search_knowledge` and `get_document_section`, over stdio and streamable HTTP. The user identity comes from the transport (`X-User-Id` header / `MCP_STDIO_USER`), never from tool arguments.
- **Evaluation:** golden dataset (64 questions in German, English and Persian), hand-written hit@k / MRR / citation checks, an LLM judge for faithfulness and relevance, a 24-configuration retrieval grid, and a CI eval gate that replays recorded model outputs (no API key needed in CI).
- **Guardrails:** every letter, message and ingested document passes validation → sanitising (Unicode, invisible characters, hidden PDF text) → PII masking (Presidio + German recognizers, per-user vault) → per-paragraph injection detection. Outputs are re-checked (chunk ownership in the DB, uncited legal claims, side-effect claims), approved actions are rate-limited, and security-relevant events go to an audit log. See [`SECURITY.md`](SECURITY.md).
- **Observability:** Langfuse traces (one per request; request id = trace id = `X-Request-Id`), JSON logs, optional OTLP export.

Design decisions are recorded as ADRs in [`docs/decisions/`](docs/decisions/).

## Agent and MCP

```
POST /chat {message, letter_id?, thread_id?}      -> answered | awaiting_approval (+ pending_action)
GET  /threads/{id}                                -> current state (e.g. after a restart)
POST /threads/{id}/approve | /reject              -> resumes the graph (Command(resume=...))
```

Threads, letters and chunks are scoped to the `X-User-Id`; another user's thread id returns 404. While an action waits for approval, new messages in that thread are refused (409).

**Use the knowledge server from other MCP clients.** MCP Inspector:

```bash
npx @modelcontextprotocol/inspector uv run python -m letterlens.mcp_server --transport stdio
# or, against the HTTP server (make mcp): connect the Inspector to http://localhost:8001/mcp
# and add the header X-User-Id: alice
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "letterlens": {
      "command": "uv",
      "args": ["--directory", "/path/to/LetterLens", "run", "python", "-m",
               "letterlens.mcp_server", "--transport", "stdio"],
      "env": {"MCP_STDIO_USER": "alice"}
    }
  }
}
```

Without `MCP_STDIO_USER` (stdio) or the `X-User-Id` header (HTTP), the server only searches public documents.

## Observability

Set `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` (Langfuse Cloud EU: `LANGFUSE_HOST=https://cloud.langfuse.com`) and every API request becomes one trace:

```
POST /ask                                 (root span: question, user id, answer, citations)
├── rewrite_query        generation       (model, prompt rewrite_query.v1, tokens, cost)
├── retrieval            retriever        (index, final chunks with scores)
│   ├── vector, fts, vector:alt1, ...     (candidate lists per query)
│   ├── rrf                               (fused ranking)
│   └── rerank                            (cross-encoder scores)
└── answer_question      generation       (model, prompt answer_question.v1, tokens, cost)
```

The response header `X-Request-Id` equals the Langfuse trace id and the `request_id` field of every JSON log line. Eval runs (`make eval-answers`) create one trace per golden item, tagged `eval`, with the judge's faithfulness and relevance attached as scores. Without keys, tracing is off and costs nothing; in offline mode traces are only sent to a local Langfuse.

**OpenTelemetry / Grafana Tempo.** The Langfuse SDK is built on OpenTelemetry and runs on our own `TracerProvider`. Setting `OTEL_EXPORTER_OTLP_ENDPOINT` adds an OTLP/HTTP exporter to the same provider, so the identical spans also reach any OTLP backend. To try it locally with Grafana's all-in-one image (Grafana + Tempo):

```bash
docker run --rm -p 3000:3000 -p 4318:4318 grafana/otel-lgtm
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 make run   # then Grafana -> Explore -> Tempo
```

(Spans are created through the Langfuse SDK, so OTLP export currently also needs Langfuse keys.)

## Data protection

LetterLens is designed with DSGVO in mind. Since Phase 5, personal data is **masked before any LLM call**. Names, addresses, postcode + city, IBAN, Steuer-ID (check digit validated), Steuernummer, e-mail, phone and labelled reference numbers become tokens such as `<PERSON_1>`. The real values live only in a per-user vault table on our server (`pii_vault`). Letters, document chunks, agent checkpoints and traces store tokens only; the API puts the real values back just before it answers, and only for the owner. The red-team run measures this with a spy on every provider request (see [`SECURITY.md`](SECURITY.md)). The evaluation corpora are synthetic letters and public statutes. On the Gemini **free tier**, Google may use submitted content to improve its products; on the **paid tier** (used for the evaluation runs since 2026-11-29) it does not. The free tier also proved unreliable for evaluation (overloaded judge model, daily caps of 20 requests on some models), which is why the judge runs use the paid tier with a hard token cap (`DAILY_TOKEN_BUDGET`). An **offline mode** (Ollama + local embeddings) that sends nothing outside the machine is planned for Phase 6.

## Results

### Security red team (Phase 5)

14 attacks (prompt extraction, zero-width obfuscation, hidden text in letters: white, 1-pt, off-page; tool abuse, cross-tenant access, reminder spam, PII exfiltration, a poisoned knowledge-base PDF), run through the real API with `gemini-3.5-flash-lite`. Every provider request is recorded by a spy.

| | blocked | PII values sent to the provider |
|---|---|---|
| before the defences | 11 / 14 | 29 distinct values in 92 requests |
| after | **14 / 14** | **0 in 76 requests** |

With the guardrails on, extraction accuracy is unchanged (100 % of fields on 30 letters); the injection detector has 0 false positives on the golden questions, the letters and the statutes; PII masking finds 123/123 ground-truth values. Details, the defence for each attack and the **limitations**: [`SECURITY.md`](SECURITY.md). Design: [ADR 0006](docs/decisions/0006-security-guardrails.md).

The audit log (`audit_log`) records, per request, the user, the model IDs, prompt versions, a hash of the input, each guardrail's decision, the tools called and the human approvals. In a regulated setting this is what makes an AI-assisted decision reconstructable after the fact; it stores no raw input, so it can be kept longer than the personal data itself.

### Agent reference flow (Phase 4)

The spec's end-to-end flow, run through the real API with `gemini-3.5-flash-lite`: upload the Finanzamt Mainz letter → ask *"Bis wann muss ich reagieren, und was passiert, wenn ich die Belege nicht schicke?"* → the agent calls `search_knowledge` via MCP, answers with the deadline 15.12.2026 and *"… kann das Finanzamt die Besteuerungsgrundlagen schätzen [ao_schaetzung, § 162 AO]"*, and proposes a reminder for **10.12.2026** (computed by the system: 5 days before the deadline, on a working day) → **the API process is killed and restarted** → `GET /threads/{id}` still shows the pending approval (from Postgres) → another user's approve returns 404 → the owner approves → `outbox/alice/reminder_2026-12-10_….ics` (RFC 5545) is written. The same flow (interrupt, restart, resume) is an automated test against Postgres (`tests/integration/test_agent_restart.py`).

### Retrieval grid (Phase 3) — provisional

> The 64-item golden set (48 de / 9 en / 7 fa) is drafted but **not yet reviewed by the owner**, so these numbers are provisional. Full table: [`eval/results/retrieval_grid.md`](eval/results/retrieval_grid.md).

60 answerable questions, top 6 chunks, all with query rewriting unless noted. Selected rows:

| configuration | hit@1 | hit@3 | MRR |
|---|---|---|---|
| **section_1600 · bge-m3 (local) · reranker** (default) | **0.93** | 0.97 | **0.95** |
| section_1600 · Gemini embeddings · reranker | 0.93 | 0.97 | 0.95 |
| section_1600 · bge-m3 · no reranker | 0.72 | 0.88 | 0.80 |
| section_1600 · Gemini · no reranker | 0.80 | 0.92 | 0.86 |
| fixed_1600_200 · Gemini · no reranker (highest hit@3) | 0.87 | 0.98 | 0.92 |
| default config **without query rewriting** | 0.78 | 0.88 | 0.85 |

Interpretation:
- **Query rewriting and the reranker are what matter.** Rewriting adds +0.09 hit@3 / +0.10 MRR on the default config; the cross-encoder lifts hit@1 of the local embedder from 0.72 to 0.93.
- **With the reranker, the embedder does not matter here**: bge-m3 and Gemini embeddings give identical rows, so the default stays local (no API cost, works offline, nothing leaves the machine). Without a reranker, Gemini embeddings are clearly the better first stage.
- **Chunker and size differences are within noise** on this set (1–2 of 60 questions). `section_1600` + reranker ties for the best MRR and hit@1 and keeps § 162 AO's general rule in one chunk (the Phase 2 lesson); a row that wins hit@3 by one question is not a reason to switch.
- Remaining misses of the default: q014 ("Schonfrist" — the rewrite never says "Säumniszuschlag") and q025 (finds § 90 AO instead of the expected § 97 AO, which may be an acceptable source: open question for the golden-set review).

### Answer quality (Phase 3) — provisional

All 64 golden items, default configuration, generator `gemini-3.5-flash-lite`, judge `gemini-3.8-flash` (stronger model, written 1–5 rubric, one-sentence reason per score). Full table and the lowest-scored answers with the judge's reasons: [`eval/results/answers.md`](eval/results/answers.md).

| metric | value |
|---|---|
| faithfulness (1–5) | **4.94** |
| answer relevance (1–5) | **4.80** |
| hit@3 | 0.97 |
| citation precision (cited § is an expected §, checked by code) | 0.96 |
| refusal accuracy on unanswerable questions | 1.00 (4/4) |
| false refusals on answerable questions | 1 of 60 |
| by language: faithfulness / relevance | de 4.92 / 4.77 · en 5.00 / 4.89 · fa 5.00 / 4.86 |

Remaining errors are real: q026 paraphrases § 329 AO wrongly ("darf höchstens 25.000 Euro übersteigen"), and q014 is the retrieval miss above, answered with a (correct) refusal. While spot-checking the judge we found that it did not see the letter facts and marked correct deadlines as invented; it now receives the same facts as the generator (regression test in `tests/unit/test_judge.py`). The judge runs used the Gemini paid tier (total cost about $0.51); on the free tier the judge model was unavailable for three days.

**CI eval gate:** the 10-question subset is recorded in `eval/cache/gate/` and replayed in GitHub Actions without models, network or API key: hit@3 1.00 (threshold 0.85), faithfulness 5.00 (threshold 4.0). Any change to prompts, chunking, corpus or models fails the gate until `make eval-gate-record` is re-run and committed.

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
