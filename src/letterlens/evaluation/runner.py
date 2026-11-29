"""Evaluation runs: retrieval grid, answer quality, CI gate.

All LLM calls go through `LLMClient` with the response cache on, embeddings
and reranker scores through record/replay caches, so a rerun costs nothing
and the CI gate can replay without models or network.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Literal

from pydantic_ai import ModelQuotaExceededError

from letterlens.config import Settings
from letterlens.evaluation.golden import GoldenItem, letter_truth
from letterlens.evaluation.judge import judge_answer
from letterlens.evaluation.metrics import (
    RankedChunk,
    RetrievalScores,
    aggregate,
    citation_precision,
)
from letterlens.evaluation.replay import CachingEmbedder, CachingReranker, KVCache, Mode
from letterlens.generation.answer import ask, facts_block, rewrite_query
from letterlens.ingestion.chunkers import chunker_from_name
from letterlens.ingestion.documents import load_public_document
from letterlens.ingestion.embedders import EmbedderKind, make_embedder
from letterlens.ingestion.pipeline import ingest
from letterlens.ingestion.sources import load_sources
from letterlens.ingestion.store import ChunkStore
from letterlens.letters.models import Brief
from letterlens.llm.client import LLMClient
from letterlens.llm.usage import UsageStore
from letterlens.observability.tracing import tracing
from letterlens.retrieval.reranker import CrossEncoderReranker
from letterlens.retrieval.retriever import HybridRetriever, RetrievedChunk, RetrieverConfig

log = logging.getLogger(__name__)

GRID_CHUNKERS = [
    "fixed_800_100",
    "fixed_1600_200",
    "recursive_800_100",
    "recursive_1600_200",
    "section_800",
    "section_1600",
]


@dataclass(frozen=True)
class GridConfig:
    chunker: str
    embedder: EmbedderKind
    rerank: bool
    rewrite: bool = True
    index_name: str | None = None  # override, e.g. a throwaway index for the CI gate

    @property
    def index(self) -> str:
        if self.index_name:
            return self.index_name
        return self.chunker + ("_gemini" if self.embedder == "gemini" else "")

    @property
    def label(self) -> str:
        parts = [self.chunker, self.embedder, "rerank" if self.rerank else "no-rerank"]
        if not self.rewrite:
            parts.append("no-rewrite")
        return " · ".join(parts)


def full_grid() -> list[GridConfig]:
    return [
        GridConfig(c, e, r)
        for c in GRID_CHUNKERS
        for e in ("local", "gemini")
        for r in (True, False)
    ]


def brief_for(item: GoldenItem) -> Brief | None:
    if item.letter is None:
        return None
    truth = letter_truth(item.letter)
    return Brief.model_validate({k: truth[k] for k in Brief.model_fields})


@dataclass
class EvalContext:
    """Shared, cached components for one eval run."""

    settings: Settings
    store: ChunkStore
    usage: UsageStore
    cache_dir: Path
    mode: Mode = "record"
    exact_search: bool = False  # True for the CI gate: deterministic across index rebuilds
    _embedders: dict[str, CachingEmbedder] = field(default_factory=dict)
    _reranker: CachingReranker | None = None
    _query_cache: KVCache | None = None
    _rerank_cache: KVCache | None = None

    def __post_init__(self) -> None:
        self._query_cache = KVCache(self.cache_dir / "embeddings.json")
        self._rerank_cache = KVCache(self.cache_dir / "rerank.json")

    def embedder(self, kind: EmbedderKind) -> CachingEmbedder:
        if kind not in self._embedders:
            inner = (
                None if self.mode == "replay" else make_embedder(self.settings, self.usage, kind)
            )
            model = (
                self.settings.embed_model_gemini
                if kind == "gemini"
                else self.settings.embed_model_local
            )
            assert self._query_cache is not None
            self._embedders[kind] = CachingEmbedder(
                inner, self._query_cache, model_name=model, mode=self.mode
            )
        return self._embedders[kind]

    def reranker(self) -> CachingReranker:
        if self._reranker is None:
            inner = (
                None
                if self.mode == "replay"
                else CrossEncoderReranker(
                    self.settings.rerank_model, device=self.settings.torch_device
                )
            )
            assert self._rerank_cache is not None
            self._reranker = CachingReranker(
                inner, self._rerank_cache, model_name=self.settings.rerank_model, mode=self.mode
            )
        return self._reranker

    def save(self) -> None:
        for c in (self._query_cache, self._rerank_cache):
            if c is not None:
                c.save()

    def prune(self) -> int:
        n = sum(c.prune() for c in (self._query_cache, self._rerank_cache) if c is not None)
        self.save()
        return n


async def ensure_index(ctx: EvalContext, index: str, chunker: str, kind: EmbedderKind) -> None:
    """Build (or incrementally update) an index from the confirmed public sources."""
    docs = [load_public_document(s) for s in load_sources() if s.confirmed]
    stats = await ingest(
        ctx.store,
        index=index,
        chunker=chunker_from_name(chunker),
        embedder=ctx.embedder(kind),
        docs=docs,
        owner="public",
        prune=True,
    )
    if stats.chunks_added:
        log.info("index %s: +%d chunks", index, stats.chunks_added)


async def rewrites_for(items: Sequence[GoldenItem], client: LLMClient) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for item in items:
        queries, _lang, _usage = await rewrite_query(client, item.question, brief_for(item))
        out[item.id] = queries
    return out


def make_retriever(ctx: EvalContext, cfg: GridConfig) -> HybridRetriever:
    s = ctx.settings
    return HybridRetriever(
        ctx.store,
        ctx.embedder(cfg.embedder),
        ctx.reranker() if cfg.rerank else None,
        RetrieverConfig(
            index=cfg.index,
            k_vector=s.retrieval_k_vector,
            k_fts=s.retrieval_k_fts,
            rrf_k=s.rrf_k,
            rerank=cfg.rerank,
            rerank_candidates=s.rerank_candidates,
            top_n=s.rerank_top_n,
            exact_search=ctx.exact_search,
        ),
    )


@dataclass
class GridRow:
    config: GridConfig
    scores: RetrievalScores
    misses: list[str]  # item ids with no relevant chunk in the returned list


async def run_retrieval(
    ctx: EvalContext,
    items: Sequence[GoldenItem],
    configs: Sequence[GridConfig],
    rewrites: dict[str, list[str]],
) -> list[GridRow]:
    answerable = [i for i in items if i.answerable]
    # Embed every unique query once per embedder, in batches (cheap for Gemini).
    for kind in {c.embedder for c in configs}:
        uniq = sorted({q for i in answerable for q in [i.question, *rewrites.get(i.id, [])]})
        await ctx.embedder(kind).embed_queries(uniq)
    rows = []
    for cfg in configs:
        retriever = make_retriever(ctx, cfg)
        runs, misses = [], []
        for item in answerable:
            alt = rewrites.get(item.id, []) if cfg.rewrite else []
            res = await retriever.retrieve(item.question, user_id=None, alt_queries=alt)
            ranked = [RankedChunk(c.section, c.content) for c in res.chunks]
            runs.append((ranked, item.expected_sections))
            if not any(r.section in item.expected_sections for r in ranked) and not any(
                f"{s} –" in r.content for r in ranked for s in item.expected_sections
            ):
                misses.append(item.id)
        rows.append(GridRow(cfg, aggregate(runs), misses))
        log.info(
            "%-48s hit@3=%.2f mrr=%.2f", cfg.label, rows[-1].scores.hit_at_3, rows[-1].scores.mrr
        )
        ctx.save()
    return rows


@dataclass
class AnswerRow:
    id: str
    lang: str
    category: str
    answerable_expected: bool
    answerable_predicted: bool
    hit_at_3: float
    faithfulness: int
    relevance: int
    citation_precision: float | None
    cited_sections: list[str | None]
    answer: str
    faithfulness_reason: str
    relevance_reason: str


async def run_answers(
    ctx: EvalContext,
    items: Sequence[GoldenItem],
    cfg: GridConfig,
    gen_client: LLMClient,
    judge_client: LLMClient,
) -> list[AnswerRow]:
    retriever = make_retriever(ctx, cfg)
    rows = []
    for item in items:
        # One Langfuse trace per eval item (tag "eval"), with the judge scores attached.
        with tracing.trace(
            f"eval.answer {item.id}",
            tags=["eval", cfg.label],
            input={"question": item.question},
            metadata={"item": item.id, "config": cfg.label},
        ) as root:
            try:
                row = await _answer_one(item, cfg, retriever, gen_client, judge_client)
            except ModelQuotaExceededError as exc:
                # Free-tier daily quotas are real: stop cleanly, keep what we have
                # (all finished calls are cached), and let the report say "partial".
                log.warning(
                    "quota exhausted at %s (%s); stopping with partial results",
                    item.id,
                    exc.model_name,
                )
                break
            root.update(output={"answer": row.answer})
            trace_id = tracing.current_trace_id()
        tracing.score(trace_id, "faithfulness", row.faithfulness, row.faithfulness_reason)
        tracing.score(trace_id, "relevance", row.relevance, row.relevance_reason)
        rows.append(row)
        ctx.save()
    return rows


async def _answer_one(
    item: GoldenItem,
    cfg: GridConfig,
    retriever: HybridRetriever,
    gen_client: LLMClient,
    judge_client: LLMClient,
) -> AnswerRow:
    from letterlens.evaluation.metrics import hit_at_k  # noqa: PLC0415

    brief = brief_for(item)
    res = await ask(
        item.question,
        user_id=None,
        client=gen_client,
        retriever=retriever,
        brief=brief,
        rewrite=cfg.rewrite,
    )
    chunks: list[RetrievedChunk] = res.retrieval.chunks
    with tracing.observation("judge", as_type="evaluator"):
        verdict = (
            await judge_answer(
                judge_client,
                question=item.question,
                reference=item.expected_answer,
                chunks=chunks,
                answer=res.answer.answer,
                facts=facts_block(brief),
            )
        ).output
    cited = [c.section for c in res.answer.citations]
    ranked = [RankedChunk(c.section, c.content) for c in chunks]
    return AnswerRow(
        id=item.id,
        lang=item.lang,
        category=item.category,
        answerable_expected=item.answerable,
        answerable_predicted=res.answer.answerable,
        hit_at_3=hit_at_k(ranked, item.expected_sections, 3) if item.answerable else 0.0,
        faithfulness=verdict.faithfulness,
        relevance=verdict.relevance,
        citation_precision=citation_precision(cited, item.expected_sections)
        if item.answerable
        else None,
        cited_sections=cited,
        answer=res.answer.answer,
        faithfulness_reason=verdict.faithfulness_reason,
        relevance_reason=verdict.relevance_reason,
    )


def summarise_answers(rows: Sequence[AnswerRow]) -> dict[str, Any]:
    ans = [r for r in rows if r.answerable_expected]
    unans = [r for r in rows if not r.answerable_expected]
    precisions = [r.citation_precision for r in ans if r.citation_precision is not None]

    def by_lang(lang: str) -> dict[str, Any]:
        sub = [r for r in rows if r.lang == lang]
        return {
            "n": len(sub),
            "faithfulness": mean(r.faithfulness for r in sub) if sub else None,
            "relevance": mean(r.relevance for r in sub) if sub else None,
        }

    return {
        "n": len(rows),
        "faithfulness_mean": mean(r.faithfulness for r in rows) if rows else None,
        "relevance_mean": mean(r.relevance for r in rows) if rows else None,
        "hit_at_3": mean(r.hit_at_3 for r in ans) if ans else None,
        "citation_precision_mean": mean(precisions) if precisions else None,
        "answered_without_citation": sum(1 for r in ans if not r.cited_sections),
        "refusal_accuracy": (
            sum(1 for r in unans if not r.answerable_predicted) / len(unans) if unans else None
        ),
        "false_refusals": sum(1 for r in ans if not r.answerable_predicted),
        "by_lang": {lang: by_lang(lang) for lang in ("de", "en", "fa")},
    }


def provisional_note(items: Sequence[GoldenItem]) -> str:
    unreviewed = sum(1 for i in items if not i.reviewed)
    if unreviewed == 0:
        return "All items reviewed by the owner."
    return (
        f"**PROVISIONAL:** {unreviewed} of {len(items)} golden items are not yet reviewed by the "
        "owner (`reviewed: false`). Numbers will be replaced after the review."
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, default=_default) + "\n", encoding="utf-8"
    )


def _default(o: Any) -> Any:
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    if isinstance(o, set):
        return sorted(o)
    return str(o)


GateMode = Literal["record", "replay"]
