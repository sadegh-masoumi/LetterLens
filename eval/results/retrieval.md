# Retrieval eval

**PROVISIONAL:** 10 of 10 golden items are not yet reviewed by the owner (`reviewed: false`). Numbers will be replaced after the review.

9 answerable golden questions (ci); relevance = the chunk belongs to an expected § (see `src/letterlens/evaluation/metrics.py`). Every row uses LLM query rewriting unless marked; top 6 chunks are returned. Sorted by hit@3, then MRR.

| # | chunker | embedder | reranker | hit@1 | hit@3 | hit@5 | MRR | misses |
|---|---|---|---|---|---|---|---|---|
| 1 | section_1600 | local | on | 0.89 | 1.00 | 1.00 | 0.94 | 0 |

## Ablation: query rewriting

| configuration | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| section_1600 · local · rerank (with rewriting) | 0.89 | 1.00 | 1.00 | 0.94 |
| section_1600 · local · rerank · no-rewrite | 0.67 | 0.78 | 1.00 | 0.77 |

## Misses of the best configuration

none
