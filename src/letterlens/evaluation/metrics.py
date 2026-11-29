"""Retrieval and citation metrics, written by hand.

Relevance is judged at the level of *legal sections*: a retrieved chunk is
relevant if it belongs to one of the item's expected sections. The golden
set names sections, not chunk ids, so the same labels work for every
chunker and chunk size in the grid.

* hit@k: 1 if at least one relevant chunk is among the first k results.
  Answers "did the generator get to see the right law at all?".
* MRR (mean reciprocal rank): 1/rank of the first relevant chunk (0 if none),
  averaged. Rewards putting it at the top, not just somewhere in the list.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class RankedChunk:
    section: str | None
    content: str


def is_relevant(chunk: RankedChunk, expected_sections: set[str]) -> bool:
    """Relevant if the chunk's section is expected, or if the chunk *contains* the
    start of an expected section (structure-blind chunkers label a chunk by the
    section it starts in, even when the next § begins inside it)."""
    if chunk.section in expected_sections:
        return True
    return any(f"{s} –" in chunk.content for s in expected_sections)


def first_relevant_rank(chunks: Sequence[RankedChunk], expected: set[str]) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if is_relevant(chunk, expected):
            return rank
    return None


def hit_at_k(chunks: Sequence[RankedChunk], expected: set[str], k: int) -> float:
    rank = first_relevant_rank(chunks, expected)
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(chunks: Sequence[RankedChunk], expected: set[str]) -> float:
    rank = first_relevant_rank(chunks, expected)
    return 0.0 if rank is None else 1.0 / rank


@dataclass(frozen=True)
class RetrievalScores:
    n: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float


def aggregate(runs: Sequence[tuple[Sequence[RankedChunk], set[str]]]) -> RetrievalScores:
    """Average the metrics over items (each item = its ranked chunks + expected sections)."""
    if not runs:
        return RetrievalScores(0, 0.0, 0.0, 0.0, 0.0)
    return RetrievalScores(
        n=len(runs),
        hit_at_1=mean(hit_at_k(c, e, 1) for c, e in runs),
        hit_at_3=mean(hit_at_k(c, e, 3) for c, e in runs),
        hit_at_5=mean(hit_at_k(c, e, 5) for c, e in runs),
        mrr=mean(reciprocal_rank(c, e) for c, e in runs),
    )


def citation_precision(cited_sections: Sequence[str | None], expected: set[str]) -> float | None:
    """Share of the answer's citations that point to an expected section.

    None when the answer cites nothing (counted separately, not as 0 or 1).
    Checked by code, not by the judge: it is a fact about ids and labels.
    """
    if not cited_sections:
        return None
    return sum(1 for s in cited_sections if s in expected) / len(cited_sections)
