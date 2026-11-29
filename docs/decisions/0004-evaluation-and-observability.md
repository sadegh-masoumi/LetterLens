# ADR 0004: Evaluation and observability

- **Status:** accepted (numbers provisional until the owner reviews the golden set)
- **Date:** 2026-11-26

## Context

Phase 3 must make quality measurable (golden set, retrieval metrics, LLM judge, experiment grid, CI gate) and every request observable (Langfuse, OpenTelemetry).

## Decisions

### Evaluation

1. **Golden set = 64 drafted items** (48 de, 9 en, 7 fa; 4 unanswerable; 4 tied to synthetic letters) in `eval/golden/golden_qa.jsonl`, each with `expected_sources` at **section level** (`§ 162 AO`). Section labels work for every chunker and size, unlike chunk ids. Until the owner sets `reviewed: true`, every result is labelled **provisional**.
2. **Metrics by hand.** hit@1/3/5 and MRR over the returned top 6; a chunk is relevant if its section is expected *or* it contains the start of an expected section (structure-blind chunkers label a chunk by where it starts). Citation precision is checked by code (cited § ∈ expected §); refusal accuracy on unanswerable items by the `answerable` flag.
3. **LLM-as-judge** with the eval model (`gemini-3.8-flash`, stronger than the Flash-Lite generator), a written 1–5 rubric for faithfulness and relevance, and a one-sentence reason per score. Known biases (length, confidence, shared blind spots) are why citations are checked by code and reasons are kept for spot checks. **Judge availability:** on the Gemini free tier `gemini-3.8-flash` was unavailable for three days (HTTP 503, timeouts, then quota errors after a few calls; `gemini-3.6-flash` took 1–2 min per call, `gemini-4-hydrogen` is capped at 20 requests/day). The owner enabled billing; all recorded judge runs use `gemini-3.8-flash` on the paid tier (≈ $0.51 in total) with a hard `DAILY_TOKEN_BUDGET` cap. The guard now waits out short quota windows (Retry-After ≤ 5 min) and fails fast on daily caps. **Judge bug found by spot-checking:** the judge did not receive the letter facts and scored correct deadlines from the letter as invented (q002: faithfulness 3); it now sees the same facts block as the generator (q002: 5), with a regression test.
4. **Grid** = 6 chunker configs (fixed/recursive/section × 800/1600) × bge-m3/Gemini × reranker on/off = 24 rows, all with query rewriting, plus a no-rewrite ablation. Query rewrites, query embeddings and reranker scores are computed once and cached; the whole grid reruns in minutes.
5. **Chosen default: `section_1600` + bge-m3 + reranker.** Tied best MRR (0.95) and hit@1 (0.93). With the reranker, Gemini embeddings give identical results, so the local embedder wins on cost and the offline/DSGVO story. Differences between chunkers are 1–2 questions out of 60 (within noise); the reranker (+0.21 hit@1 for bge-m3) and query rewriting (+0.09 hit@3, +0.10 MRR on the default) are the effects that matter.
6. **CI eval gate by record/replay.** `make eval-gate-record` runs the 10-question subset with the real models and stores every LLM response, embedding and reranker score in `eval/cache/gate/` (plus a manifest with model ids). CI replays with **no models, no network, no API key**; a cache miss fails the job with instructions. Thresholds live in `eval/thresholds.yaml`. Consequence: any change to prompts, chunking, corpus or models forces a re-record, so its quality numbers are part of the same review. The statute XML snapshots in `data/raw/*.zip` are committed so CI chunks exactly the recorded corpus. **Determinism:** CI rebuilds the index, and HNSW is an approximate index built with randomness, so a rebuilt index can return a different candidate at the margin (the end-to-end record/replay test caught exactly this). The gate therefore uses exact vector search (sequential scan, cheap at ~100–200 chunks) and every ranking has a stable `id` tie-break. A complete recording prunes cache entries it did not use, so the committed cache stays exact.

### Observability

7. **Langfuse Cloud EU, SDK v5.** One trace per request; the request id (`X-Request-Id`, 32 hex) *is* the trace id and appears in every JSON log line. Each LLM call is one `generation` (model, prompt version, tokens, cost; cache hits marked, cost 0). Retrieval is a `retriever` span with child spans per stage carrying the candidate lists. Eval runs create one trace per item with the judge's scores attached.
8. **Manual generations instead of Pydantic AI auto-instrumentation.** `Agent.instrument_all()` would add its own LLM spans; together with ours that double-counts tokens. Manual spans also cover cache hits, which never reach Pydantic AI.
9. **OTLP to Tempo via the same TracerProvider.** Langfuse gets our own `TracerProvider`; `OTEL_EXPORTER_OTLP_ENDPOINT` adds an OTLP exporter to it, so the identical spans can go to Grafana Tempo. Limitation: spans are created through the Langfuse SDK, so OTLP export currently requires Langfuse keys.
10. **Off by default.** No keys → all tracing calls are no-ops. Offline mode never sends traces to a non-local host.

## Consequences

- Eval numbers are only as good as the golden set; the owner review is part of the definition of done.
- Re-recording the gate cache is a deliberate step in any PR that changes model behaviour.
- Prompt and letter text (synthetic) appear in traces; Phase 5 masks PII before anything leaves the process.
