"""Hybrid retriever: vector + full-text -> RRF -> optional cross-encoder -> top-n.

Every stage's candidates and scores are returned (`RetrievalResult.stages`),
for debugging, for the eval grid and, in Phase 3, for Langfuse traces.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field

from letterlens.ingestion.embedders import Embedder
from letterlens.ingestion.store import ChunkStore
from letterlens.observability.tracing import tracing
from letterlens.retrieval.fusion import reciprocal_rank_fusion
from letterlens.retrieval.reranker import Reranker
from letterlens.retrieval.search import Hit, fulltext_search, owners_for, vector_search


@dataclass(frozen=True)
class StageScores:
    vector_rank: int | None = None
    vector_score: float | None = None
    fts_rank: int | None = None
    fts_score: float | None = None
    rrf_rank: int | None = None
    rrf_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    id: int
    source: str
    page: int | None
    section: str | None
    content: str
    scores: StageScores


@dataclass
class RetrievalResult:
    query: str
    index: str
    chunks: list[RetrievedChunk]
    stages: dict[str, list[dict[str, float | int]]] = field(default_factory=dict)
    queries: list[str] = field(default_factory=list)


@dataclass
class RetrieverConfig:
    index: str
    k_vector: int = 20
    k_fts: int = 20
    rrf_k: int = 60
    rerank: bool = True
    rerank_candidates: int = 30
    top_n: int = 6
    exact_search: bool = False  # bypass HNSW (deterministic; for replayable evals)


def _trace_stages(result: RetrievalResult, index: str) -> None:
    """One child span per stage with its candidate list (ids + scores), for debugging
    "why did the right § not show up?" directly in Langfuse."""
    for stage, hits in result.stages.items():
        with tracing.observation(stage, as_type="span", metadata={"index": index}) as s:
            s.update(output=hits[:30])


def round_robin(rankings: list[list[int]], n: int) -> list[int]:
    """Take the 1st of each ranking, then the 2nd of each, ... (deduplicated) until n."""
    out: list[int] = []
    for depth in range(max((len(r) for r in rankings), default=0)):
        for ranking in rankings:
            if depth < len(ranking) and ranking[depth] not in out:
                out.append(ranking[depth])
                if len(out) == n:
                    return out
    return out


class HybridRetriever:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        reranker: Reranker | None,
        config: RetrieverConfig,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.config = config

    async def _first_stage(self, query: str, owners: list[str]) -> tuple[list[Hit], list[Hit]]:
        cfg = self.config
        query_vec = await self.embedder.embed_query(query)
        vec_hits, fts_hits = await asyncio.gather(
            asyncio.to_thread(
                vector_search, self.store, index=cfg.index, query_vec=query_vec,
                owners=owners, k=cfg.k_vector, exact=cfg.exact_search,
            ),
            asyncio.to_thread(
                fulltext_search, self.store, index=cfg.index, query=query,
                owners=owners, k=cfg.k_fts,
            ),
        )  # fmt: skip
        return vec_hits, fts_hits

    async def retrieve(
        self, query: str, *, user_id: str | None, alt_queries: Sequence[str] = ()
    ) -> RetrievalResult:
        with tracing.observation(
            "retrieval",
            as_type="retriever",
            input={"query": query, "alt_queries": list(alt_queries)},
            metadata={
                "index": self.config.index,
                "rerank": self.config.rerank,
                "top_n": self.config.top_n,
                "embedder": self.embedder.model_name,
            },
        ) as span:
            result = await self._retrieve(query, user_id=user_id, alt_queries=alt_queries)
            span.update(
                output=[
                    {
                        "id": c.id,
                        "section": c.section,
                        "source": c.source,
                        "rerank": c.scores.rerank_score,
                        "rrf": c.scores.rrf_score,
                    }
                    for c in result.chunks
                ]
            )
            _trace_stages(result, self.config.index)
            return result

    async def _retrieve(
        self, query: str, *, user_id: str | None, alt_queries: Sequence[str] = ()
    ) -> RetrievalResult:
        """Retrieve for `query` (and optional rewritten `alt_queries`, "multi-query").

        Each query contributes a vector ranking and a full-text ranking; all of
        them are fused with RRF. The reranker scores against the first
        alternative query if given (a rewritten query is phrased like the
        statutes), else against the original question.
        """
        cfg = self.config
        owners = owners_for(user_id)
        queries = [query, *[q for q in alt_queries if q and q != query]]

        # 1. Two independent first-stage searches per query.
        per_query = await asyncio.gather(*(self._first_stage(q, owners) for q in queries))
        rankings: list[list[int]] = []
        by_id: dict[int, Hit] = {}
        vec_rank: dict[int, tuple[int, float]] = {}
        fts_rank: dict[int, tuple[int, float]] = {}
        stages: dict[str, list[dict[str, float | int]]] = {}
        for qi, (vec_hits, fts_hits) in enumerate(per_query):
            suffix = "" if qi == 0 else f":alt{qi}"
            rankings += [[h.id for h in vec_hits], [h.id for h in fts_hits]]
            stages[f"vector{suffix}"] = [{"id": h.id, "score": h.score} for h in vec_hits]
            stages[f"fts{suffix}"] = [{"id": h.id, "score": h.score} for h in fts_hits]
            for ranks, hits in ((vec_rank, vec_hits), (fts_rank, fts_hits)):
                for i, h in enumerate(hits, start=1):
                    by_id.setdefault(h.id, h)
                    if h.id not in ranks or i < ranks[h.id][0]:
                        ranks[h.id] = (i, h.score)  # best rank over all queries

        # 2. Fuse by rank.
        fused = reciprocal_rank_fusion(rankings, k=cfg.rrf_k)
        rrf_rank = {cid: (i, s) for i, (cid, s) in enumerate(fused, start=1)}
        stages["rrf"] = [{"id": cid, "score": s} for cid, s in fused]

        # 3. Optional cross-encoder over the best fused candidates. With rewritten
        #    queries, each candidate is scored against every rewritten query and
        #    keeps its best score: a chunk only has to answer one information need.
        candidates = [cid for cid, _ in fused[: cfg.rerank_candidates]]
        rerank: dict[int, tuple[int, float]] = {}
        if cfg.rerank and self.reranker is not None and candidates:
            rerank_queries = queries[1:] or [query]
            texts = [by_id[c].content for c in candidates]
            score_lists = [await self.reranker.score(q, texts) for q in rerank_queries]
            scores = [max(col) for col in zip(*score_lists, strict=True)]
            ordered = sorted(zip(candidates, scores, strict=True), key=lambda x: -x[1])
            rerank = {cid: (i, s) for i, (cid, s) in enumerate(ordered, start=1)}
            stages["rerank"] = [{"id": cid, "score": s} for cid, s in ordered]
            # Round-robin over the rewritten queries: every information need
            # ("until when?", "what happens?") gets its best chunks into the top n,
            # instead of one need with high scores taking all slots.
            per_need = [
                [cid for cid, _ in sorted(zip(candidates, sl, strict=True), key=lambda x: -x[1])]
                for sl in score_lists
            ]
            final_ids = round_robin(per_need, cfg.top_n)
        else:
            final_ids = candidates[: cfg.top_n]

        def scores_for(cid: int) -> StageScores:
            v, f, r, x = vec_rank.get(cid), fts_rank.get(cid), rrf_rank.get(cid), rerank.get(cid)
            return StageScores(
                vector_rank=v[0] if v else None, vector_score=v[1] if v else None,
                fts_rank=f[0] if f else None, fts_score=f[1] if f else None,
                rrf_rank=r[0] if r else None, rrf_score=r[1] if r else None,
                rerank_rank=x[0] if x else None, rerank_score=x[1] if x else None,
            )  # fmt: skip

        chunks = [
            RetrievedChunk(
                id=cid, source=by_id[cid].source, page=by_id[cid].page,
                section=by_id[cid].section, content=by_id[cid].content, scores=scores_for(cid),
            )
            for cid in final_ids
        ]  # fmt: skip
        return RetrievalResult(
            query=query, index=cfg.index, chunks=chunks, stages=stages, queries=queries
        )
