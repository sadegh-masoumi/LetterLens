"""Reciprocal Rank Fusion (Cormack et al., 2009), written out by hand.

    rrf(d) = Σ over rankings r that contain d of  1 / (k + rank_r(d))

Why ranks and not scores? Cosine similarity (0..1, typically 0.4-0.7 here)
and ts_rank_cd (0..~1, unbounded, heavily skewed) are on different scales;
adding them would let one system dominate. Ranks are comparable across
systems. `k` (default 60) damps the advantage of the very top ranks: with k=60
rank 1 scores 1/61 ≈ 0.0164 and rank 10 scores 1/70 ≈ 0.0143, so a document
found by *both* searches (even at modest ranks) beats one found by only one.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence


def reciprocal_rank_fusion[K: Hashable](
    rankings: Sequence[Sequence[K]], k: int = 60
) -> list[tuple[K, float]]:
    """Fuse ranked lists of ids. Returns (id, score) sorted by score, best first.

    Ties are broken by first appearance (earlier lists, earlier ranks win),
    which keeps the output deterministic.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    scores: dict[K, float] = {}
    first_seen: dict[K, int] = {}
    order = 0
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            if item not in first_seen:
                first_seen[item] = order
                order += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
