# ADR 0003: Ingestion and hybrid retrieval

- **Status:** accepted (chunk size provisional until the Phase 3 grid)
- **Date:** 2026-11-26

## Context

Phase 2 builds the RAG core: a public knowledge base of German statutes, chunking, embeddings, pgvector, keyword search, fusion, re-ranking and cited answers, with per-user isolation.

## Decisions

1. **Corpus = official statute XML.** 20 documents (64 §§ of AO, BGB, BetrKV) from gesetze-im-internet.de `xml.zip`, one download per law. Statutes are *amtliche Werke* (§ 5 UrhG); the owner pre-confirmed them. Statutes have no pages, so their citations are `[source, § N LAW]`. Two official brochures (PDF) are listed but unconfirmed; the PDF loader (header/footer removal, de-hyphenation, NFKC, page + heading tracking) exists and is unit-tested for them and for users' own PDFs.
2. **Chunkers by hand, sizes in characters.** `Fixed`, `Recursive` (paragraph → sentence → hard split, greedy merge, overlap in whole pieces) and `Section` (never crosses a §, repeats the heading on every sub-chunk). A German sentence splitter knows legal abbreviations (`Abs.`, `gem.`, `z. B.`) and dates; law names (`AO`, `BGB`) are not abbreviations.
3. **Default index `section_1600`.** On the reference question, `section_800` split § 162 AO so that its general rule ((1) + (2)) landed in a small chunk that lost to the transfer-pricing special cases; `section_1200` passed 3/4, `section_1600` 4/4 (then 10/12 across three languages). One question is not evidence enough: the Phase 3 grid over the golden set decides finally.
4. **One table, many indexes.** `chunks` carries `index_name` and `owner`; an `indexes` row fixes chunker, embedding model and dimension (1024). Mixing embedding models in one index raises `IndexMismatchError`. `vector(1024)` fits bge-m3 natively and Gemini via reduced output dimensions.
5. **HNSW + iterative scans.** `vector_cosine_ops` HNSW index; queries set `hnsw.iterative_scan = relaxed_order` (pgvector ≥ 0.8) so the `index_name`/`owner` filter cannot starve the result list.
6. **Keyword search = Postgres FTS, OR-query.** Generated `tsvector` (`german` config) + GIN. `plainto_tsquery` is rewritten from AND to OR, ranked by `ts_rank_cd`. Not BM25 (no corpus IDF); acceptable at this size, and fusion/re-ranking compensate.
7. **Access control in SQL.** Every first-stage query has `owner = ANY(['public', :user])`; `/chunks/{id}` and `letters` lookups include the owner in the `WHERE` clause and return 404 for foreign ids. The integration test checks that no foreign chunk appears in *any* stage, not only the final list.
8. **RRF (k=60) by hand**, over 2 rankings per query.
9. **Query rewriting (decomposition + concept hints).** The colloquial, possibly English/Persian question shares no words with the statutes ("Belege nicht schicken" vs. "Mitwirkungspflicht", "schätzen"). One LLM call turns it into 1–3 formal German queries, one per information need, and may name the legal concept (a light form of HyDE). The original question is still searched too ("multi-query"), so a bad rewrite cannot hide everything. The same call reports the question's language, which is passed to the answer step (the answer model otherwise drifted to German).
10. **Cross-encoder re-ranking with per-need round-robin.** `bge-reranker-v2-m3` scores 30 fused candidates against each rewritten query (max per candidate); the final top 6 are taken round-robin over the queries so every information need ("until when?", "what happens?") gets context.
11. **Citations by number.** The model cites `[n]`; the server maps numbers to chunk metadata and renders labels. Unknown numbers are dropped and reported; an answer without valid citations is marked not answerable.
12. **Only structured letter facts reach the prompts.** `/ask` passes the extracted `Brief`, not the raw letter text, to the rewrite and answer prompts. This keeps the hidden injection in the reference letter away from those prompts until Phase 5.
13. **Gemini embeddings through the guard.** The retry/budget logic moved from `LLMClient` into `CallGuard`, shared by chat and embedding calls. The embedding API reports no token counts, so tokens are *estimated* (chars/4) for the budget.
14. **CI uses CPU-only torch** on Linux (`tool.uv.sources`), macOS keeps PyPI torch with `mps`.

## Consequences

- `/ask` costs two LLM calls (rewrite + answer), ~2–3k tokens.
- Answers vary between runs (rewrites differ); quality is measured as a rate (`make check-reference`), not a single run.
- The local models need ~4.5 GB download once. A stale Hugging Face token on a machine broke downloads; implicit tokens are disabled because the models are public.
