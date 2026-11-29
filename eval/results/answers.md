# Answer quality

**PROVISIONAL:** 64 of 64 golden items are not yet reviewed by the owner (`reviewed: false`). Numbers will be replaced after the review.



Configuration: section_1600 · local · rerank. Generator: `gemini-3.5-flash-lite`; judge: `gemini-3.8-flash` (`prompts/judge_answer.v1.md`, scores 1–5). Letter questions use the letter's ground truth as facts.

| metric | value |
|---|---|
| questions | 64 |
| faithfulness (mean, 1–5) | 4.94 |
| answer relevance (mean, 1–5) | 4.80 |
| hit@3 (answerable) | 0.97 |
| citation precision (cited § is an expected §) | 0.96 |
| answerable questions answered without any citation | 1 |
| false refusals (answerable, but said 'not in sources') | 1 |
| refusal accuracy (unanswerable questions) | 1.00 |

| language | n | faithfulness | relevance |
|---|---|---|---|
| de | 48 | 4.92 | 4.77 |
| en | 9 | 5.00 | 4.89 |
| fa | 7 | 5.00 | 4.86 |

## Lowest-scoring answers

| id | F | R | reason |
|---|---|---|---|
| q026 | 1 | 2 | The answer mixes up the statutory phrasing and contradicts the source by stating that the fine may at most exceed 25,000 euros ('darf höchstens 25.000 Euro übersteigen') instead of stating that it must not exceed 25,000 euros. |
| q014 | 5 | 1 | The answer does not provide the information requested by the user and misses all key points of the reference answer. |
| q002 | 5 | 4 | The answer provides the deadline and legal consequence of non-consent, but omits the substantive condition mentioned in the reference answer that an increase is only mandatory up to the local reference rent. |
| q008 | 5 | 4 | The answer covers the key remedy and relevant time limits, though it omits the absolute one-year cutoff mentioned in the reference answer. |
| q025 | 5 | 4 | The answer provides the correct legal basis from the available sources, but does not provide an explicit, direct 'Ja' upfront to clearly answer the question. |
| q043 | 5 | 4 | The answer provides the correct notice period according to the reference answer, but misses the secondary detail that the notice must be in written form (§ 568 BGB). |
| q048 | 5 | 4 | The answer accurately explains the core calculation formula, but omits the three-day grace period included in the reference answer. |
| q057 | 5 | 4 | The answer directly answers the main question about the maximum deposit amount, though it omits the secondary detail from the reference answer regarding the option to pay in three installments. |
