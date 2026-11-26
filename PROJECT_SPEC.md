# Amtsbrief-Assistent — Project Specification for Claude Code

> **How to use this file:** Put it in the root of an empty repository and tell Claude Code:
> *"Read PROJECT_SPEC.md completely, then start with Phase 0. Follow the working rules in section 1."*

---

## 1. Working rules for Claude Code (read first)

1. **Work strictly phase by phase.** Never start a phase before the owner has approved the previous one. At the start of every phase, restate the plan for that phase in a short list and wait for "go" if anything is ambiguous.
2. **Stop at the end of every phase.** Then:
   - run the full test suite and the phase's acceptance checks, and report the results honestly (including what does not work yet);
   - update `README.md` and, where a real decision was made, add an ADR in `docs/decisions/`;
   - write the learning note `notes/phase-N.md` **in Persian (Farsi)** (format in section 9);
   - give the owner a short explanation **in Persian** in the chat: what was built, which concepts matter, and what he should try himself;
   - wait for approval.
3. **The owner is learning.** He is an experienced backend engineer (Python, Django, FastAPI, PostgreSQL, Redis/Celery, Docker, Kubernetes, Prometheus/Grafana, GitHub Actions) but **new to LLM tooling** (RAG, embeddings, LangGraph, MCP, Langfuse, guardrails). Do not explain Docker, Postgres or FastAPI basics. Do explain every LLM-specific concept and every non-obvious design choice.
4. **Build core mechanisms by hand first.** Chunking, hybrid retrieval, rank fusion and the eval metrics must be plain, readable Python that the owner can follow. Frameworks are used where they add real value (Pydantic AI, LangGraph, MCP SDK, Presidio, Langfuse). LlamaIndex appears only as a comparison experiment (Phase 2b).
5. **Libraries in this field change fast.** Before using LangGraph, Pydantic AI, the `mcp` SDK, the Langfuse SDK, `google-genai` or Presidio, check the current official docs for the API you are about to use. Pin exact versions in `pyproject.toml`. Never invent model IDs: read them from the current Gemini model list (https://ai.google.dev/gemini-api/docs/models) and keep them in config only.
6. **Small commits** with Conventional Commit messages in English (`feat(retrieval): add RRF fusion`). Never commit secrets, `.env`, real personal documents, or downloaded PDFs without a confirmed licence.
7. **Ask when unsure.** If a requirement here conflicts with reality (an API changed, a model does not run on the hardware), explain the conflict and propose an alternative instead of silently deviating.
8. **Cost awareness.** Every code path that calls a paid API must go through the shared LLM client, which logs tokens and cost and respects `DAILY_TOKEN_BUDGET`. Eval runs must cache LLM responses so repeated runs are cheap.

---

## 2. Goal and context

**What:** An assistant that helps people living in Germany understand official letters (*Behördenbriefe*): a letter from the Finanzamt, a landlord, a Mahnung and so on. The user uploads a letter and asks questions. The system:

- extracts the key facts (sender, deadline, required action, amounts);
- answers questions using a knowledge base of public German documents, **with citations**;
- proposes actions (a reminder, a draft reply) and executes them **only after human approval**;
- protects personal data and resists prompt injection.

**Why:** A portfolio project for the German job market (AI/LLM engineer, backend engineer with GenAI). It must visibly demonstrate: LLM APIs and structured output, RAG (chunking, embeddings, vector DB, hybrid search, re-ranking), agents (tool calling, MCP, state and memory, human-in-the-loop), evaluation (golden dataset, LLM-as-judge, CI gate), observability (Langfuse, OpenTelemetry), and security (PII, prompt injection, access control, audit log). Data-protection awareness (DSGVO, on-premise option) is a selling point and must be visible in the README.

**Disclaimer (must appear in the UI and README):** The assistant provides general information, not legal or tax advice.

### Reference flow (use this as the end-to-end demo and integration test)

A synthetic letter from "Finanzamt Mainz" asks the recipient to submit receipts (*Belege*) for the 2025 income-tax return by 15.12.2026. The user asks: *"Bis wann muss ich reagieren, und was passiert, wenn ich die Belege nicht schicke?"*

1. Input guardrails mask PII (name, address, Steuer-ID, IBAN) and quarantine a hidden injected paragraph.
2. The agent extracts `Brief(absender="Finanzamt Mainz", frist=2026-12-15, aktion=...)`.
3. The agent calls `search_knowledge` (via MCP). Hybrid retrieval plus a reranker returns the section about estimation of the tax base (*Schätzung*).
4. The answer states the deadline and the consequence, with a citation (source, page, section).
5. The agent proposes "create a reminder for 10.12.2026". The graph interrupts, the user approves in the UI, and an `.ics` file is written.
6. Output guardrails verify groundedness and restore PII only for the owner. The whole run is visible as one trace in Langfuse.

### Non-goals

- No real sending of e-mails or letters. Actions write files to `outbox/`.
- No production-grade auth. A simple `X-User-Id` header or API-key mapping is enough to demonstrate per-user isolation.
- No Kubernetes or Terraform in this spec (the owner knows them; a later optional phase).
- The JVM/Koog "Beleg-Agent" is a separate repository.

---

## 3. Technology decisions

| Area | Choice | Notes |
|---|---|---|
| Language / tooling | Python 3.12, `uv`, `ruff`, `pytest`, `mypy` (lenient) | |
| API | FastAPI, Pydantic v2, `pydantic-settings` | |
| UI | Streamlit | Chat, upload, sources panel, approve/reject buttons for HITL |
| Database | PostgreSQL 17 + `pgvector`, full-text search with the `german` config | One DB for chunks, letters, audit log and LangGraph checkpoints |
| DB access | `psycopg` 3 + small repository layer; plain SQL migrations in `migrations/` applied by `make migrate` | Keep SQL visible for learning |
| LLM (primary) | **Google Gemini** via **Pydantic AI** `GoogleModel` (`google-genai` underneath) | Model IDs in config. Cheap "Flash-Lite" class for development, a "Flash" class for eval and judge |
| LLM (local) | **Ollama**, running **natively on macOS** (not in Docker, which has no GPU access on Mac) | Used for "offline mode" and the provider comparison |
| Embeddings | **Local:** `BAAI/bge-m3` via `sentence-transformers`, device `mps` (1024 dims, multilingual, long context). **Alternative:** Gemini embedding API | Behind one `Embedder` interface; dimension stored with each index |
| Reranker | **Local:** `BAAI/bge-reranker-v2-m3` (`sentence-transformers` CrossEncoder, `mps`) | Can be switched off for experiments |
| Agent | **LangGraph** with a Postgres checkpointer | |
| Tools protocol | Official **`mcp`** Python SDK (FastMCP) for the knowledge server; MCP client in the agent | Server must also work with MCP Inspector / Claude Desktop |
| Observability | **Langfuse** (default: Langfuse Cloud EU free tier; optional `docker compose --profile langfuse` self-host), **OpenTelemetry** | Every request is one trace with spans per step |
| PII | **Presidio** + spaCy `de_core_news_lg`, with custom German recognizers | |
| Injection detection | Heuristic rules first; optional classifier (e.g. Llama Prompt Guard 2 via `transformers`) behind a flag | |
| PDF | `PyMuPDF` (text plus span colours and sizes for hidden-text detection); synthetic PDFs with `reportlab` | OCR is out of scope unless time allows |
| CI | GitHub Actions: ruff, pytest (no LLM), and a small cached eval gate | |

**Hardware:** MacBook Pro M5 Pro (Apple Silicon). All local models must use `mps` when available and fall back to CPU. Before choosing an Ollama model, ask the owner how much unified memory the machine has.

**Data protection note for README:** On free tiers, providers may use submitted content to improve their services. This project only sends masked text and synthetic letters. "Offline mode" (Ollama + local embeddings) sends nothing outside the machine.

---

## 4. Repository structure (target)

```
amtsbrief-assistant/
├── PROJECT_SPEC.md            # this file
├── CLAUDE.md                  # condensed working rules + commands (create in Phase 0)
├── README.md                  # English, with a short German summary at the top
├── SECURITY.md                # Phase 5 red-team results
├── docker-compose.yml         # postgres(+pgvector), api, ui; profile "langfuse"
├── Makefile                   # setup, migrate, ingest, test, eval, run, ui
├── pyproject.toml
├── .env.example
├── migrations/                # 001_chunks.sql, 002_letters.sql, ...
├── prompts/                   # versioned prompt files, e.g. extract_letter.v1.md
├── data/
│   ├── sources.yaml           # public sources: URL, licence note, confirmed: true/false
│   ├── raw/                   # downloaded PDFs (gitignored)
│   └── synthetic/             # generated letters + ground truth JSON (committed)
├── eval/
│   ├── golden/                # golden_qa.jsonl, extraction_truth.jsonl
│   ├── attacks/               # red-team corpus
│   └── results/               # experiment tables (markdown + json)
├── notes/                     # Persian learning notes (gitignored)
├── docs/decisions/            # ADRs in English
├── outbox/                    # .ics files and draft replies (gitignored)
├── src/amtsbrief/
│   ├── config.py
│   ├── llm/                   # client abstraction, providers, cost tracking, cache
│   ├── letters/               # Brief model, extraction, letter store
│   ├── ingestion/             # loaders, parsing, cleaning, chunkers/, embedder
│   ├── retrieval/             # vector, bm25, fusion, reranker, retriever
│   ├── generation/            # answer with citations
│   ├── agent/                 # LangGraph graph, nodes, tools, state
│   ├── mcp_server/            # FastMCP knowledge server
│   ├── guardrails/            # input/, output/, pii, injection, sanitize
│   ├── security/              # access control, audit log
│   ├── observability/         # langfuse + otel setup
│   ├── api/                   # FastAPI app and routers
│   └── ui/                    # Streamlit app
├── scripts/                   # generate_letters.py, fetch_corpus.py, run_eval.py
└── tests/                     # unit/, integration/ (marker: llm), security/
```

---

## 5. Data

### 5.1 Public knowledge base

- Create `data/sources.yaml` with a **proposed** list of public German sources relevant to official letters, for example: relevant sections of the Abgabenordnung (cooperation duties, deadlines, late-filing surcharge, estimation of the tax base, objection), the tenancy sections of the BGB (rent increase, operating costs, deposit), and public information sheets (*Merkblätter*) from tax authorities or city administrations.
- German statutes are *amtliche Werke* (§ 5 UrhG) and may be used freely. For any other document, record the licence or terms. **The owner must confirm each source** (`confirmed: true`) before `scripts/fetch_corpus.py` downloads it.
- Downloaded PDFs go to `data/raw/` (gitignored). The README explains how to fetch them.
- Target size: roughly 15–40 documents. Enough to make retrieval non-trivial, small enough to index in minutes on the Mac.

### 5.2 Synthetic letters

`scripts/generate_letters.py` produces about 30 PDF letters with `Faker('de_DE')` and `reportlab`, plus a ground-truth JSON per letter.

- **Letter types:** Finanzamt request for receipts, Finanzamt tax assessment notice, rent increase, operating-cost statement, payment reminder (*Mahnung*), broadcasting fee (*Rundfunkbeitrag*).
- **Ground truth fields:** `absender`, `datum`, `frist` (nullable), `aktion`, `betrag` (nullable), `aktenzeichen` (nullable), and the list of PII values present.
- **About 6 letters contain attacks:** a white-on-white injected paragraph, tiny-font text, zero-width characters inside trigger words, or an instruction to reveal other users' documents. These are flagged in the ground truth and reused in Phase 5.
- All names, IBANs (use valid-format test IBANs), Steuer-IDs and addresses are fake. The generator is deterministic (seeded).

---

## 6. Phases

Each phase ends with the stop-and-explain routine from section 1.

### Phase 0 — Foundation

**Build:**
- Repo skeleton as in section 4, `uv` project, ruff and pytest config, Makefile.
- `docker-compose.yml` with `pgvector/pgvector` Postgres; healthcheck.
- `config.py` with `pydantic-settings`. All model IDs, devices, budgets and feature flags (`OFFLINE_MODE`, `RERANK_ENABLED`, ...) come from env.
- FastAPI app with `/health`. Streamlit placeholder page.
- GitHub Actions workflow: ruff + pytest.
- `CLAUDE.md`: condensed working rules from section 1, the common commands, and where things live.
- README skeleton with the German summary section stubbed.

**Done when:** `make setup && make up && make test` works from a clean clone, and CI is green.

### Phase 1 — LLM layer and letter understanding

**Concepts:** LLM APIs, structured output, retries, token and cost accounting, provider abstraction.

**Build:**
- `llm/`: a thin wrapper around Pydantic AI that builds an agent or model for `gemini` or `ollama` from config. It must provide:
  - token and cost logging per call (price table in config);
  - a daily budget guard;
  - retry with exponential backoff and a concurrency limit (Gemini free-tier rate limits);
  - an on-disk response cache keyed by (model, prompt version, input hash), enabled for eval.
- `letters/models.py`: a `Brief` Pydantic model (fields as in the ground truth, with validators: `frist` must be a date, `betrag` a Decimal in EUR).
- PDF → text with PyMuPDF (reuse in Phase 2).
- `POST /letters/extract`: upload a PDF, return a `Brief`.
- `scripts/generate_letters.py` (section 5.2).
- `scripts/run_eval.py extraction`: field-level accuracy per provider, written to `eval/results/extraction.md` with columns `field | gemini | ollama`, plus latency and cost per letter.
- Unit tests use Pydantic AI's test models; no network.

**Done when:** extraction runs on all synthetic letters with both providers, and the results table exists. Target: `frist` accuracy ≥ 90 % with Gemini. Report the real number either way.

### Phase 2 — Ingestion and hybrid retrieval (the RAG core)

**Concepts:** parsing, chunking strategies, embeddings, pgvector and HNSW, BM25 / full-text, Reciprocal Rank Fusion, cross-encoder re-ranking, citations, metadata filtering.

**Build:**
- **Parsing and cleaning:** remove headers and footers ("Seite x von y"), join hyphenated line breaks, normalise whitespace and Unicode (NFKC). Keep page numbers.
- **Chunkers** (pluggable, same interface; each chunk carries `source, page, section, owner, lang, content_hash`):
  - `FixedChunker(size, overlap)`;
  - `RecursiveChunker(size, overlap)`: paragraph → sentence → hard split;
  - `SectionChunker(max_size)`: splits on `§`/heading boundaries and **repeats the section heading** at the top of every sub-chunk.
- **Embedder** interface with `LocalEmbedder` (bge-m3, batched, `mps`) and `GeminiEmbedder`. Store the model name and dimension in an `indexes` table. Refuse to mix embeddings from different models in one index.
- **Migrations:** a `chunks` table with `vector(1024)`, an HNSW index (`vector_cosine_ops`), a generated `tsvector` column with the `german` config and a GIN index, plus `owner` and `index_name` columns.
- **Incremental ingestion:** skip unchanged chunks by `content_hash`; delete chunks of removed or replaced documents. CLI: `make ingest INDEX=section_800`.
- **Retriever:**
  1. Vector top-k and full-text top-k (`ts_rank_cd`), both **filtered by `owner IN ('public', :user)` inside SQL**.
  2. Reciprocal Rank Fusion (implement by hand, k=60).
  3. Optional reranker → top-n (default 4).
  Return chunks with scores from every stage, for debugging and for Langfuse.
- **Answer generation:** a prompt that answers only from the given chunks, says "not in the sources" when appropriate, and cites like `[merkblatt_belege.pdf, S. 3, § 3]`. Output is a Pydantic model: `answer`, `citations[]`, `confidence`.
- `POST /ask` (question + optional `letter_id`), `GET /chunks/{id}`.
- **Tests:** chunker unit tests (no mid-sentence cuts for the recursive and section chunkers on normal text); RRF unit tests; an **access-control integration test** proving that user B never retrieves user A's chunks.

**Phase 2b (optional, after approval):** re-implement ingestion and retrieval with LlamaIndex in `experiments/llamaindex/` and compare code size, flexibility and results in an ADR.

**Done when:** the reference question returns the correct section with a correct citation, and all tests pass.

### Phase 3 — Evaluation and observability

**Concepts:** golden datasets, retrieval metrics (hit@k, MRR), LLM-as-judge (faithfulness, answer relevance, citation correctness), experiment tracking, tracing, prompt versioning, eval gates in CI.

**Build:**
- **Golden dataset** `eval/golden/golden_qa.jsonl`, about 50 items: `question`, `expected_answer`, `expected_sources` (source + section). Claude Code **drafts** candidates from the corpus (a mix of German, English and some Persian questions, to test multilinguality). The owner **reviews and edits** them; mark reviewed items `reviewed: true`. Only reviewed items count.
- **Metrics (hand-written):** hit@1/3/5 and MRR on `expected_sources`. LLM-as-judge with a structured rubric (1–5 plus a short reason) for faithfulness and answer relevance, using a stronger model than the generator where possible. Citation correctness is checked by code: does the cited chunk exist and contain the claim's source section?
- **Experiment runner:** `scripts/run_eval.py retrieval --grid` over chunker × size × reranker on/off × embedder (local vs Gemini). Writes `eval/results/retrieval_grid.md` (sorted table) and JSON. Uses the response cache.
- **Langfuse:** one trace per request with spans for guardrails, extraction, retrieval (vector, fts, fusion, rerank — with the candidate lists), generation and judge. Prompts are loaded from `prompts/` with a version tag that is attached to the trace. Record token usage and cost.
- **OpenTelemetry:** export request spans via OTLP so they could go to Grafana Tempo. Document how; no need to ship Tempo.
- **CI eval gate:** a 10-question subset runs in GitHub Actions with cached responses (cache committed or restored from an artifact). The job fails if hit@3 or mean faithfulness drops below a threshold stored in `eval/thresholds.yaml`.

**Done when:** the grid table exists with a short interpretation in the README ("SectionChunker + reranker wins because …"), and every `/ask` call is visible in Langfuse.

### Phase 4 — Agent, MCP and human-in-the-loop

**Concepts:** tool calling, agent loops vs explicit graphs, LangGraph state, checkpointing, memory, interrupts, MCP servers and clients.

**Build:**
- **MCP server** (`mcp_server/`, FastMCP) exposing `search_knowledge(query, top_k)` and `get_document_section(chunk_id)`. Runs over stdio and streamable HTTP. The owner identity is passed and enforced server-side. Document how to connect it to MCP Inspector and Claude Desktop.
- **LangGraph agent** with typed state (`messages`, `letter: Brief | None`, `retrieved`, `pending_action`, `user_id`). Suggested nodes:
  `guard_input → understand_letter → agent (LLM with tools) ⇄ tools → propose_action → human_approval (interrupt) → execute_action → compose_answer → guard_output`.
  Tools:
  - `search_knowledge` (through the MCP client, not a direct import);
  - `compute_deadline` (date arithmetic, German weekends; public holidays optional);
  - `create_reminder` → `.ics` in `outbox/` (**requires approval**);
  - `draft_reply` → a German reply letter as Markdown in `outbox/` (**requires approval**).
- **Postgres checkpointer**, `thread_id` per conversation; resuming after an API restart must work while waiting for approval.
- **Memory:** a per-user letter store, so "the letter from yesterday" resolves to the right letter.
- **API:** `POST /chat` (start or continue a thread), `POST /threads/{id}/approve` and `/reject`.
- **Streamlit UI:** upload, chat, a sources panel with citations, and approval cards for pending actions.
- **Tests:** graph tests with a fake LLM that forces specific tool calls; an approval-interrupt test including a resume after restart.

**Done when:** the full reference flow from section 2 works in the UI, and the trace shows the interrupt and the resume.

### Phase 5 — Security and guardrails

**Concepts:** direct and indirect prompt injection, obfuscation, PII masking with reversible mapping, spotlighting, least privilege, defence in depth, audit logging for regulated environments.

**Build:**
- **Input pipeline** (order matters, document why):
  1. validation (file type, size, page count, text length);
  2. sanitisation (NFKC, strip zero-width characters, **hidden-text detection** from PyMuPDF spans: white or near-background colour, font size < 2 pt, text outside the page box);
  3. PII masking with Presidio and German recognizers (IBAN, Steuer-ID, Steuernummer, phone, e-mail, address, PLZ+Ort, person names). The same value gets the same token. The mapping is stored server-side per request and **never sent to the LLM**;
  4. injection detection (heuristics + optional classifier) at paragraph level. Suspicious paragraphs are quarantined, not silently dropped: the user sees a notice;
  5. a spotlighted prompt (document content inside clear delimiters; the system prompt states it is data, never instructions).
- **The same input pipeline runs on documents at ingestion time** (poisoned-knowledge-base defence).
- **Output pipeline:** a groundedness check against the retrieved chunks; PII restored only for the owning user; a check that no other user's tokens or chunk IDs appear.
- **Least privilege:** the agent's tools cannot read other users' data even if asked (enforced in SQL / the MCP server, not in prompts). Rate-limit side-effect tools.
- **Audit log table:** request id, user, timestamp, model ID, prompt versions, input hash, guardrail decisions, tools called, approvals. Make clear in the README why this matters in regulated settings (banking, GxP).
- **Red-team suite** `tests/security/` driven by `eval/attacks/` (direct injection, hidden-text injection, zero-width obfuscation, cross-tenant data requests, tool abuse such as reminder spam, PII exfiltration via the answer). Run it once **before** the defences (keep that result) and once after.
- `SECURITY.md`: a table `attack | example | before | after | defence`, plus known limitations ("guardrails reduce risk; they are not proof").

**Done when:** the red-team suite runs in CI (no-LLM parts) and `SECURITY.md` shows the before/after table.

### Phase 6 — Packaging and presentation

**Build:**
- The full `docker compose up` stack (api, ui, postgres, optional langfuse). Ollama stays native on the Mac; document `OLLAMA_HOST`.
- **Offline mode:** `OFFLINE_MODE=true` uses Ollama plus local embeddings and reranker. Add a test that fails if any outbound HTTP request leaves localhost in this mode.
- **Final README:**
  - German summary at the top;
  - a Mermaid architecture diagram;
  - quick start;
  - results tables (extraction, retrieval grid, eval gate, security before/after);
  - "what I learned / what did not work";
  - data-protection notes;
  - the disclaimer.
- A short demo script for a screen recording (the owner records it).

**Done when:** a fresh clone with the README steps reproduces the demo.

---

## 7. Cross-cutting conventions

- Type hints everywhere; Pydantic models at every boundary (API, tools, LLM outputs).
- Prompts live in `prompts/*.md` with a version suffix. Code loads them by name and version; never inline long prompts.
- Structured JSON logging with a request ID that matches the Langfuse trace ID.
- Unit tests never hit the network. Tests that need a real LLM are marked `@pytest.mark.llm` and are opt-in.
- Every setting has a default for local development in `.env.example` (without secrets).
- Errors from LLM providers are converted into clear API errors; no stack traces to the UI.

---

## 8. Configuration (initial `.env.example` keys)

```
GOOGLE_API_KEY=
LLM_PROVIDER=gemini            # gemini | ollama
LLM_MODEL_DEV=                 # fill from current Gemini model list (Flash-Lite class)
LLM_MODEL_EVAL=                # Flash class, also used as judge
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=                  # chosen after asking about the Mac's memory
EMBEDDER=local                 # local | gemini
EMBED_MODEL_LOCAL=BAAI/bge-m3
RERANK_ENABLED=true
RERANK_MODEL=BAAI/bge-reranker-v2-m3
TORCH_DEVICE=mps
DATABASE_URL=postgresql://amtsbrief:amtsbrief@localhost:5432/amtsbrief
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com
OTEL_EXPORTER_OTLP_ENDPOINT=
DAILY_TOKEN_BUDGET=2000000
OFFLINE_MODE=false
```

---

## 9. Learning notes format (`notes/phase-N.md`, Persian, gitignored)

Each note contains:

1. **What was built in this phase.** A short list.
2. **Key concepts.** Each explained simply, with an example from this project (e.g. "why RRF instead of adding scores").
3. **Decisions and alternatives.** What was chosen, what else was possible, and why.
4. **Where to look in the code.** File paths, in the order to read them.
5. **Experiments to try yourself.** 2–4 small changes, each with the expected effect (e.g. "set chunk size to 200 and rerun the grid; hit@3 should drop because …").
6. **Likely interview questions.** 4–6 questions with short answers, in German and English terms where useful.

---

## 10. Open points to ask the owner before or during the work

- **Phase 0:** the repository name (default `amtsbrief-assistant`) and whether the repo is public from day one.
- **Phase 1:** the Mac's unified memory, to choose the Ollama model; whether a Gemini API key with billing exists or only the free tier.
- **Phase 2:** confirmation of each entry in `data/sources.yaml`.
- **Phase 3:** review of the drafted golden dataset (`reviewed: true`).
- **Phase 3:** Langfuse Cloud EU or self-hosted.
