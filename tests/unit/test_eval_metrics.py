from __future__ import annotations

import pytest

from letterlens.evaluation.metrics import (
    RankedChunk,
    aggregate,
    citation_precision,
    hit_at_k,
    is_relevant,
    reciprocal_rank,
)

EXP = {"§ 162 AO"}


def chunks(*sections: str | None) -> list[RankedChunk]:
    return [RankedChunk(s, f"text of {s}") for s in sections]


def test_hit_at_k_and_mrr() -> None:
    ranked = chunks("§ 90 AO", "§ 97 AO", "§ 162 AO", "§ 109 AO")
    assert hit_at_k(ranked, EXP, 1) == 0.0
    assert hit_at_k(ranked, EXP, 3) == 1.0
    assert reciprocal_rank(ranked, EXP) == pytest.approx(1 / 3)
    assert reciprocal_rank(chunks("§ 1 AO"), EXP) == 0.0


def test_structure_blind_chunk_containing_section_start_counts() -> None:
    c = RankedChunk(
        "§ 161 AO", "... Ende von 161.\n\n§ 162 AO – Schätzung von Besteuerungsgrundlagen"
    )
    assert is_relevant(c, EXP)
    assert not is_relevant(RankedChunk("§ 161 AO", "erwähnt § 162 AO nur im Text"), EXP)


def test_aggregate_averages_over_items() -> None:
    s = aggregate([(chunks("§ 162 AO"), EXP), (chunks("§ 1 AO", "§ 162 AO"), EXP)])
    assert (s.n, s.hit_at_1, s.hit_at_3) == (2, 0.5, 1.0)
    assert s.mrr == pytest.approx((1 + 0.5) / 2)
    assert aggregate([]).n == 0


def test_citation_precision() -> None:
    assert citation_precision(["§ 162 AO", "§ 90 AO"], EXP) == 0.5
    assert citation_precision([], EXP) is None
