from __future__ import annotations

import pytest

from letterlens.retrieval.fusion import reciprocal_rank_fusion
from letterlens.retrieval.retriever import round_robin


def test_rrf_scores_match_formula() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_found_by_both_beats_top_of_one() -> None:
    vector = ["x", "y", "z", "shared"]
    keyword = ["k1", "k2", "k3", "shared"]
    ranked = [item for item, _ in reciprocal_rank_fusion([vector, keyword])]
    assert ranked[0] == "shared"


def test_ties_are_deterministic_first_seen_wins() -> None:
    ranked = [item for item, _ in reciprocal_rank_fusion([["a"], ["b"]])]
    assert ranked == ["a", "b"]


def test_empty_rankings_and_invalid_k() -> None:
    assert reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)


def test_small_k_favours_top_ranks() -> None:
    # Rank 2 in both lists beats rank 1 in one list: k=1 -> 1/3 + 1/3 = 0.67 > 1/2.
    # But rank 4 in both lists loses to rank 1 in one: k=1 -> 1/5 + 1/5 = 0.4 < 0.5.
    # (With k=60 the second case flips: 2/64 > 1/61; larger k rewards agreement more.)
    lists = [["top", "both"], ["other", "both"]]
    assert reciprocal_rank_fusion(lists, k=1)[0][0] == "both"
    assert (
        reciprocal_rank_fusion([["top", "x", "y", "both"], ["o", "p", "q", "both"]], k=1)[0][0]
        == "top"
    )


def test_round_robin_gives_each_need_a_slot() -> None:
    assert round_robin([[1, 2, 3], [9, 8, 7]], 4) == [1, 9, 2, 8]
    assert round_robin([[1, 2], [1, 3]], 3) == [1, 2, 3]  # duplicates skipped
    assert round_robin([], 3) == []
