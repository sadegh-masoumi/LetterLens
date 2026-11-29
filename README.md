# LetterLens

> **Kurzfassung (Deutsch).** LetterLens hilft Menschen in Deutschland, Behördenbriefe zu verstehen. Man lädt einen Brief hoch (Finanzamt, Vermieter, Mahnung) und bekommt die wichtigsten Fakten: Absender, **Frist**, geforderte Handlung, Betrag, Aktenzeichen. Fragen dazu beantwortet das System auf Basis amtlicher Gesetzestexte (AO, BGB, BetrKV) **mit Quellenangaben**, auf Deutsch, Englisch oder Persisch. Eine Erinnerung im Kalender oder einen Antwortentwurf schlägt der Agent nur vor: ausgeführt wird erst **nach Bestätigung durch den Menschen**. Personenbezogene Daten werden vor jedem Aufruf eines Sprachmodells maskiert; versteckte Anweisungen in Briefen (weißer Text, Mini-Schrift, Text außerhalb der Seite) werden erkannt und gemeldet. Mit `OFFLINE_MODE=true` läuft alles lokal (Ollama und lokale Modelle), ohne dass Daten den Rechner verlassen. Ein Portfolio-Projekt zu LLM-APIs, RAG, Agenten, Evaluation und Sicherheit.

> ⚠️ **Disclaimer:** LetterLens provides general information, not legal or tax advice. / LetterLens bietet allgemeine Informationen, keine Rechts- oder Steuerberatung.

LetterLens is an assistant for German official letters (*Behördenbriefe*). You upload a letter and ask questions; the system

- extracts the key facts (sender, deadline, required action, amounts) as validated structured output;
- answers questions from a knowledge base of public German statutes, **with citations** that the server, not the model, renders;
- proposes actions (a calendar reminder, a draft reply) and runs them **only after human approval**;
- masks personal data before any LLM call and resists prompt injection (red team: 11/14 → 14/14 attacks blocked);
- runs fully offline if you want (Ollama + local embedding and reranking models).

It is a portfolio project: LLM APIs with structured output, RAG with hybrid search and re-ranking, an agent (LangGraph, MCP, human-in-the-loop), evaluation with a CI gate, observability and security. Core mechanisms (chunking, hybrid retrieval, RRF, metrics, guardrails) are written by hand. Full plan: [`PROJECT_SPEC.md`](PROJECT_SPEC.md).

## Quick start (Docker)

Requirements: Docker Desktop with **≥ 10 GB memory** (Settings → Resources; the local embedding and reranking models need it), a [Gemini API key](https://aistudio.google.com/apikey), and optionally [Ollama](https://ollama.com) running natively (`ollama pull qwen2.5:14b`) for the local model and offline mode.

```bash
git clone https://github.com/sadegh-masoumi/LetterLens.git && cd LetterLens
cp .env.example .env          # then set GOOGLE_API_KEY=... (model IDs are pre-filled)
make docker-up                # build the image (~3 min), start postgres + api + ui
make docker-ingest            # knowledge base: 20 statute documents (first run downloads bge-m3)
open http://localhost:8501    # UI; API docs at http://localhost:8000/docs
```

Then upload `data/synthetic/letters/letter_001.pdf` and ask *"Bis wann muss ich reagieren, und was passiert, wenn ich die Belege nicht schicke?"*. A walkthrough for a screen recording: [`docs/demo-script.md`](docs/demo-script.md).

The first question takes several minutes because the reranker (~2.3 GB) is downloaded into the `hf-cache` volume. Afterwards a question takes about 12–18 s in Docker: the models run on CPU there, and the default `GEMINI_RPM=10` spaces LLM calls 6 s apart for the free tier. Natively on Apple silicon (Metal) retrieval takes ~3.5 s.

**Use synthetic letters.** Personal data is masked before LLM calls, but masking reduces risk; it is not a guarantee (see [`SECURITY.md`](SECURITY.md)). On the Gemini free tier Google may use submitted content.

### Native development (faster on a Mac)

Requirements: Python 3.12, [`uv`](https://docs.astral.sh/uv/), Docker (for Postgres only).

```bash
make setup      # uv sync (incl. the large German spaCy model), .env from .env.example
make up         # Postgres 17 + pgvector only
make migrate
make ingest     # knowledge base (index section_1600, bge-m3 on mps)
make run        # API on :8000
make ui         # Streamlit on :8501
make test       # 214 tests, no LLM calls, no network
```

`make help` lists all targets (evaluations, red team, MCP server, ...). All configuration is via environment variables: [`.env.example`](.env.example).

### Offline mode

```bash
OFFLINE_MODE=true OLLAMA_MODEL=qwen2.5:14b make run
```

Every component is local: Ollama for generation (also the eval judge), bge-m3 embeddings, the cross-encoder reranker, Presidio/spaCy for PII; Hugging Face downloads and telemetry are switched off before the libraries load; Langfuse/OTLP are only used with a local endpoint; Streamlit's usage statistics are off. Ollama **cloud** models (`…:cloud`) are refused, because they forward the prompt to ollama.com. `tests/integration/test_offline.py` runs real requests with every socket connection and DNS lookup to a non-local address blocked; a live run of the reference flow with `qwen2.5:14b` made 0 outbound connections (extraction 18 s, `/ask` 50 s, agent turn 51 s on an M5 Pro). The local model's answers are weaker (see the extraction results below). Models must be in the local cache from one online run.

## Architecture

```mermaid
flowchart LR
    user(["User"]) --> ui["Streamlit UI"]
    ui --> api["FastAPI"]
    mcpc(["MCP clients<br/>Inspector, Claude Desktop"]) --> mcp

    subgraph app["LetterLens"]
        api --> gin["Input guardrails<br/>sanitise · hidden text · PII mask · injection"]
        gin --> ext["Extraction<br/>Brief, structured output"]
        gin --> ask["/ask<br/>rewrite → retrieve → answer"]
        gin --> agent["LangGraph agent"]
        agent -- "tools via MCP" --> mcp["MCP knowledge server"]
        mcp --> ret
        ask --> ret["Hybrid retrieval<br/>pgvector + FTS → RRF → reranker"]
        agent --> hitl{{"Human approval<br/>interrupt / resume"}}
        hitl --> act["Reminder .ics / draft"]
        ext & ask & agent --> gout["Output guardrails<br/>ownership re-check · claims · PII restore for owner"]
        llmc["LLM client<br/>budget · cache · retry · pacing · usage"]
    end

    ext & ask & agent --> llmc
    llmc --> gem[("Gemini")]
    llmc -. "offline mode" .-> oll[("Ollama, native")]
    ret --> pg[("Postgres + pgvector<br/>chunks · letters · checkpoints<br/>pii_vault · audit_log · llm_calls")]
    agent --> pg
    api -. "traces" .-> lf[("Langfuse Cloud EU")]
```

- **API:** FastAPI (`src/letterlens/api`): `POST /letters/extract`, `POST /ask`, `POST /chat` + `/threads/{id}` (approve/reject), `GET /chunks/{id}`, `/health`, `/health/ready`. Identity is a demo header `X-User-Id` (no real auth, by design); ownership is enforced in SQL.
- **LLM layer:** `llm/client.py` is the only path to an LLM (Gemini via Pydantic AI, or Ollama). Daily token budget, response cache, concurrency + requests-per-minute pacing, retry with backoff and `Retry-After`, usage/cost logging to `llm_calls`. Prompts are versioned files in `prompts/`; model IDs live only in configuration.
- **Knowledge base:** 20 documents (64 sections of AO, BGB, BetrKV) from the official XML at gesetze-im-internet.de ([`data/sources.yaml`](data/sources.yaml)). Hand-written chunkers (fixed, recursive, section-aware), bge-m3 (local) or Gemini embeddings, incremental ingestion by content hash.
- **Retrieval:** query rewriting (question → 1–3 formal German queries + its language) → per query pgvector HNSW and Postgres full-text search, filtered by owner in SQL → Reciprocal Rank Fusion (hand-written) → cross-encoder re-ranking → top 6, round-robin per information need.
- **Answers:** grounded in the retrieved excerpts; the model cites numbers or chunk ids and the server renders `[source, § section]` labels, dropping invented ones.
- **Agent:** LangGraph `guard_input → understand_letter → agent ⇄ MCP tools → propose_action → human_approval (interrupt) → execute_action → compose_answer → guard_output`, checkpointed in Postgres (a pending approval survives a restart). Side-effect tools are never given to the LLM.
- **MCP server:** official `mcp` SDK (`MCPServer`) with `search_knowledge` and `get_document_section` over stdio and streamable HTTP; identity from the transport, never from tool arguments.
- **Evaluation:** 64-question golden set (de/en/fa), hand-written hit@k / MRR / citation precision, LLM judge, 24-configuration retrieval grid, CI eval gate replaying recorded model outputs.
- **Guardrails:** see [`SECURITY.md`](SECURITY.md): input pipeline, per-user PII vault, output checks, rate limit, audit log.
- **Observability:** Langfuse traces (request id = trace id = `X-Request-Id`), JSON logs, optional OTLP export.
- **Packaging:** one Docker image (api, ui, jobs), CPU-only torch, models in a volume, Ollama native.

Design decisions: [`docs/decisions/`](docs/decisions/) (ADRs 0001–0007).

## Results

All numbers are from synthetic letters and public statutes; the golden set is drafted but **not yet reviewed by the owner**, so retrieval and answer numbers are provisional.

| | result |
|---|---|
| Letter extraction, Gemini Flash-Lite (30 letters) | 100 % of letters fully correct; with guardrails on: 100 % |
| Letter extraction, local qwen2.5:14b | 30 % fully correct, deadline 97 % |
| Retrieval (default config, 60 answerable questions) | hit@1 0.93 · hit@3 0.97 · MRR 0.95 |
| Answer quality (64 questions, LLM judge) | faithfulness 4.94 / 5 · relevance 4.80 / 5 · citation precision 0.96 |
| CI eval gate (10 questions, replayed) | hit@3 1.00 (≥ 0.85) · faithfulness 5.00 (≥ 4.0) |
| Red team (14 attacks) | 11 blocked before the defences, **14 after**; PII to provider 29 → 0 |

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

**CI eval gate:** the 10-question subset is recorded in `eval/cache/gate/` and replayed in GitHub Actions without models, network or API key: hit@3 1.00 (threshold 0.85), faithfulness 5.00 (threshold 4.0). Any change to prompts, chunking, corpus or models fails the gate until `make eval-gate-record` is re-run and committed. The CI workflow currently runs **on demand only** (Actions → CI → *Run workflow*); locally the same checks are `make lint`, `make test` and `make eval-gate`.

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

What it shows: the small cloud model is near-perfect on clean synthetic letters; the local 14B model gets dates right but often omits reference numbers and amounts, and follows hidden injected instructions in 2 of the 4 attacks that reached it (the fifth, text placed outside the page, is clipped by PyMuPDF and never reaches the model). With the Phase 5 input guardrails the hidden text no longer reaches any model, and Gemini's accuracy stays at 100 % on masked text ([`extraction_guarded.md`](eval/results/extraction_guarded.md)). Caveat: synthetic letters are cleaner than real ones, so these numbers are an upper bound.

## What I learned / what did not work

- **One question is not an evaluation.** The reference question passed in 1 of 9 runs with the first design (§ 162 AO's general rule sat in a small chunk that lost to its special cases); query decomposition, larger section chunks and a per-need round-robin fixed it (11/12). Only the 64-question golden set and the 24-configuration grid showed what actually matters: **query rewriting (+0.09 hit@3) and the reranker (hit@1 0.72 → 0.93)**. Chunk size and embedder were within noise once a reranker was used.
- **Lexical mismatch is the real RAG problem.** Users write "Belege nicht schicken"; the statute says "Mitwirkungspflicht" and "schätzen". Full-text search found nothing and the cross-encoder scored § 162 at 0.04 until queries were rewritten into legal German.
- **Judges need the same context as the generator.** The LLM judge marked correct deadlines as hallucinated because it did not see the letter facts. Spot-checking the judge's reasons found it; a regression test keeps it fixed.
- **Model behaviour is not a guarantee.** The cloud model ignored most hidden instructions on its own, while the local 14B model followed 2 of 4. The defences that hold regardless of the model are structural: drop hidden text, mask PII, keep side effects out of the model's reach, check ownership in SQL and again on output.
- **The model will claim things it did not do.** In the red-team run the agent answered "I have created the reminder" while nothing had been executed. Only the server now reports side effects.
- **Free tiers are not an evaluation platform.** Daily caps of 20 requests and an overloaded judge model stalled the eval for days; a paid key with a hard token cap was cheaper than the time lost (all judge runs together cost about $0.51).
- **Determinism must be designed in.** HNSW search, a missing tie-break and partially recorded caches made the CI gate flaky until it used exact search, an `id` tie-break and a manifest written only after a complete recording.
- **Library details matter.** PyMuPDF silently clips off-page text (so one attack never reached the model by accident); `huggingface_hub` reads its offline flag only at import time; a stale Hugging Face token on the machine broke public downloads; spaCy's small German model tags dates as person names.
- **What did not work or is missing:** OCR for scanned letters; a prompt-injection classifier (heuristics only; the candidate model is gated); a semantic groundedness check per request (only lexical online, the LLM judge offline); real authentication; self-hosted Langfuse (v4 needs ≥ 16 GiB RAM: Langfuse Cloud EU only); the golden set and the two brochure sources still await the owner's review. Local `qwen2.5:14b` extraction is far behind Gemini (30 % vs 100 % of letters fully correct).

## Data protection

LetterLens is designed with DSGVO in mind.

- **Masking before every LLM call.** Names, addresses, postcode + city, IBAN, Steuer-ID (check digit validated), Steuernummer, e-mail, phone and labelled reference numbers become tokens such as `<PERSON_1>`. The real values live only in a per-user vault table on our server (`pii_vault`). Letters, document chunks, agent checkpoints and traces store tokens only; the API restores the values just before it answers, and only for the owner. The red-team run measures this with a spy on every provider request: 29 personal values in 92 requests before, 0 in 76 after.
- **Data minimisation in logs.** The audit log stores a hash of the input, not the input.
- **Provider terms.** On the Gemini **free tier**, Google may use submitted content to improve its products; on the **paid tier** it does not. The evaluation runs since 2026-11-29 used the paid tier with a hard token cap (`DAILY_TOKEN_BUDGET`).
- **Offline mode** sends nothing outside the machine (see above).
- **Data in this repository** is synthetic (letters generated with Faker, seeded) or public statutes (amtliche Werke, § 5 UrhG). Real letters, `.env` and `outbox/` are never committed.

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

## Status

| Phase | Topic | Status |
|---|---|---|
| 0 | Foundation (repo, config, API, DB, CI) | ✅ |
| 1 | LLM layer and letter extraction | ✅ |
| 2 | Ingestion and hybrid retrieval | ✅ |
| 3 | Evaluation and observability | ✅ (golden set review pending) |
| 4 | Agent, MCP, human-in-the-loop | ✅ |
| 5 | Security and guardrails | ✅ |
| 6 | Packaging and presentation | ✅ awaiting review |

---

> ⚠️ **General information, not legal or tax advice.** / Allgemeine Informationen, keine Rechts- oder Steuerberatung.

