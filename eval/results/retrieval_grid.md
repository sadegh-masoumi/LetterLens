# Retrieval grid

**PROVISIONAL:** 64 of 64 golden items are not yet reviewed by the owner (`reviewed: false`). Numbers will be replaced after the review.

60 answerable golden questions (all); relevance = the chunk belongs to an expected § (see `src/letterlens/evaluation/metrics.py`). Every row uses LLM query rewriting unless marked; top 6 chunks are returned. Sorted by hit@3, then MRR.

| # | chunker | embedder | reranker | hit@1 | hit@3 | hit@5 | MRR | misses |
|---|---|---|---|---|---|---|---|---|
| 1 | fixed_1600_200 | gemini | off | 0.87 | 0.98 | 1.00 | 0.92 | 0 |
| 2 | section_800 | local | on | 0.93 | 0.97 | 0.97 | 0.95 | 2 |
| 3 | section_800 | gemini | on | 0.93 | 0.97 | 0.97 | 0.95 | 2 |
| 4 | section_1600 | local | on | 0.93 | 0.97 | 0.97 | 0.95 | 2 |
| 5 | section_1600 | gemini | on | 0.93 | 0.97 | 0.97 | 0.95 | 2 |
| 6 | fixed_1600_200 | local | on | 0.92 | 0.97 | 0.97 | 0.94 | 2 |
| 7 | fixed_1600_200 | gemini | on | 0.92 | 0.97 | 0.97 | 0.94 | 2 |
| 8 | recursive_800_100 | gemini | on | 0.90 | 0.97 | 0.97 | 0.94 | 1 |
| 9 | recursive_800_100 | local | on | 0.90 | 0.97 | 0.97 | 0.93 | 1 |
| 10 | recursive_1600_200 | local | on | 0.90 | 0.97 | 0.98 | 0.93 | 1 |
| 11 | recursive_1600_200 | gemini | on | 0.90 | 0.97 | 0.98 | 0.93 | 1 |
| 12 | recursive_800_100 | gemini | off | 0.88 | 0.97 | 1.00 | 0.93 | 0 |
| 13 | fixed_800_100 | gemini | on | 0.90 | 0.95 | 0.95 | 0.93 | 1 |
| 14 | fixed_800_100 | local | on | 0.90 | 0.95 | 0.95 | 0.92 | 2 |
| 15 | section_800 | gemini | off | 0.88 | 0.95 | 0.97 | 0.92 | 0 |
| 16 | fixed_800_100 | gemini | off | 0.85 | 0.95 | 0.97 | 0.90 | 1 |
| 17 | recursive_1600_200 | gemini | off | 0.87 | 0.93 | 0.95 | 0.90 | 3 |
| 18 | fixed_800_100 | local | off | 0.78 | 0.93 | 0.95 | 0.86 | 1 |
| 19 | fixed_1600_200 | local | off | 0.72 | 0.93 | 1.00 | 0.83 | 0 |
| 20 | recursive_800_100 | local | off | 0.82 | 0.92 | 0.93 | 0.87 | 1 |
| 21 | section_1600 | gemini | off | 0.80 | 0.92 | 0.97 | 0.86 | 1 |
| 22 | section_800 | local | off | 0.77 | 0.90 | 0.92 | 0.84 | 1 |
| 23 | recursive_1600_200 | local | off | 0.73 | 0.90 | 0.95 | 0.82 | 2 |
| 24 | section_1600 | local | off | 0.72 | 0.88 | 0.95 | 0.80 | 3 |

## Ablation: query rewriting

| configuration | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| fixed_1600_200 · gemini · no-rerank (with rewriting) | 0.87 | 0.98 | 1.00 | 0.92 |
| fixed_1600_200 · gemini · no-rerank · no-rewrite | 0.72 | 0.85 | 0.95 | 0.81 |

## Misses of the best configuration

none
