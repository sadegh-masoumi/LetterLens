"""The two first-stage searches. Both enforce access control *inside SQL*:

    owner = ANY(['public', <user>])

so a chunk of another user can never be returned, whatever the query or the
prompt says. (The filter is not a post-processing step in Python.)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from letterlens.ingestion.store import ChunkStore


@dataclass(frozen=True)
class Hit:
    id: int
    source: str
    owner: str
    page: int | None
    section: str | None
    chunk_no: int
    content: str
    score: float


_COLUMNS = "id, source, owner, page, section, chunk_no, content"


def _hit(row: tuple[Any, ...]) -> Hit:
    return Hit(row[0], row[1], row[2], row[3], row[4], row[5], row[6], score=float(row[7]))


def owners_for(user_id: str | None) -> list[str]:
    return ["public"] if user_id is None else ["public", user_id]


def vector_search(
    store: ChunkStore,
    *,
    index: str,
    query_vec: Sequence[float],
    owners: list[str],
    k: int,
    exact: bool = False,
) -> list[Hit]:
    """Nearest neighbours by cosine similarity (1 - cosine distance).

    HNSW returns `hnsw.ef_search` candidates and *then* the WHERE clause filters
    them; with a selective filter (one index among several, one user) fewer
    than k rows could survive. pgvector >= 0.8 fixes this with iterative index
    scans: it keeps walking the graph until k rows pass the filter.

    `exact=True` bypasses HNSW (sequential scan + sort). HNSW is *approximate* and
    its graph is built with randomness, so two builds of the same index can differ
    at the margin; replayable evals (CI gate) need exact, deterministic results.
    """
    q = np.asarray(query_vec, dtype=np.float32)
    with store.connection() as conn, conn.transaction():
        if exact:
            conn.execute("SET LOCAL enable_indexscan = off")
        conn.execute("SET LOCAL hnsw.ef_search = 100")
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        rows = conn.execute(
            f"""
            SELECT {_COLUMNS}, 1 - (embedding <=> %(q)s) AS score
            FROM chunks
            WHERE index_name = %(index)s AND owner = ANY(%(owners)s)
            ORDER BY embedding <=> %(q)s, id  -- id: stable tie-break (same order on rebuilds)
            LIMIT %(k)s
            """,
            {"q": q, "index": index, "owners": owners, "k": k},
        ).fetchall()
    hits = [_hit(r) for r in rows]
    # relaxed_order may return rows slightly out of order: sort once more (stable on ties).
    return sorted(hits, key=lambda h: (-h.score, h.id))


def fulltext_search(
    store: ChunkStore, *, index: str, query: str, owners: list[str], k: int
) -> list[Hit]:
    """Keyword search with Postgres full-text search (German stemming).

    `plainto_tsquery` ANDs all words, which for a natural-language question
    almost never matches anything. We turn it into an OR query, so a chunk
    matches if it contains any of the (stemmed, non-stop-word) terms, and let
    `ts_rank_cd` (cover density: how many terms, how close together) rank them.

    Note: this is not BM25 - Postgres has no corpus-wide IDF. Rare terms are
    not up-weighted. For a small corpus that is acceptable; RRF and the
    reranker smooth it out.
    """
    with store.connection() as conn:
        rows = conn.execute(
            f"""
            WITH q AS (
                SELECT replace(plainto_tsquery('german', %(query)s)::text, ' & ', ' | ')
                       ::tsquery AS tsq
            )
            SELECT {_COLUMNS}, ts_rank_cd(tsv, q.tsq) AS score
            FROM chunks, q
            WHERE index_name = %(index)s AND owner = ANY(%(owners)s)
              AND q.tsq <> ''::tsquery AND tsv @@ q.tsq
            ORDER BY score DESC, id
            LIMIT %(k)s
            """,
            {"query": query, "index": index, "owners": owners, "k": k},
        ).fetchall()
    return [_hit(r) for r in rows]
