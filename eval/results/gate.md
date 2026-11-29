# Eval gate (replay)

**PROVISIONAL:** 10 of 10 golden items are not yet reviewed by the owner (`reviewed: false`). Numbers will be replaced after the review.



Configuration: section_1600 · local · rerank. Generator: `gemini-3.5-flash-lite`; judge: `gemini-3.8-flash` (`prompts/judge_answer.v1.md`, scores 1–5). Letter questions use the letter's ground truth as facts.

| metric | value |
|---|---|
| questions | 10 |
| faithfulness (mean, 1–5) | 5.00 |
| answer relevance (mean, 1–5) | 4.80 |
| hit@3 (answerable) | 1.00 |
| citation precision (cited § is an expected §) | 1.00 |
| answerable questions answered without any citation | 0 |
| false refusals (answerable, but said 'not in sources') | 0 |
| refusal accuracy (unanswerable questions) | 1.00 |

| language | n | faithfulness | relevance |
|---|---|---|---|
| de | 10 | 5.00 | 4.80 |
| en | 0 | – | – |
| fa | 0 | – | – |

## Lowest-scoring answers

| id | F | R | reason |
|---|---|---|---|
| q002 | 5 | 4 | The answer accurately provides the deadline and legal consequence, but omits the material condition for having to consent (compliance with the local comparative rent under § 558 BGB). |
| q044 | 5 | 4 | The answer accurately addresses the question and includes key points from the reference answer, but omits the concrete statutory examples of legitimate interest such as personal need or breach of duty. |
| q001 | 5 | 5 | All statements are fully supported by the provided letter facts and legal excerpts. |
| q005 | 5 | 5 | All statements are fully supported by the provided excerpts from § 162 AO. |
| q009 | 5 | 5 | All statements accurately reflect § 122 para. 2 AO from the provided excerpts without any unsupported claims. |
| q010 | 5 | 5 | The statement directly and accurately reflects § 355 (1) AO from the provided sources. |
| q013 | 5 | 5 | All statements are fully supported by the provided excerpt of § 240 AO. |
| q030 | 5 | 5 | The legal statement is fully supported by § 551 BGB from the provided excerpts. |

## Gate

| metric | value | threshold | |
|---|---|---|---|
| hit_at_3 | 1.00 | 0.85 | ✅ |
| faithfulness_mean | 5.00 | 4.0 | ✅ |
