"""End-to-end check of the eval pipeline used by the CI gate: record, then replay.

Record runs ingestion, retrieval, generation and judge with fake models and
stores every output; replay must reproduce the same summary with models that
raise if they are ever called (as in CI: no network, no API key, no weights).
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

import pytest

from letterlens.db.migrate import apply_migrations
from letterlens.evaluation.golden import load_golden
from letterlens.evaluation.replay import CachingEmbedder, CachingReranker, Mode
from letterlens.evaluation.runner import (
    EvalContext,
    GridConfig,
    ensure_index,
    run_answers,
    summarise_answers,
)
from letterlens.ingestion.store import ChunkStore
from letterlens.llm.cache import CacheMissError, ResponseCache
from letterlens.llm.client import LLMClient
from letterlens.llm.usage import InMemoryUsageStore
from tests.fakes import FakeEmbedder, KeywordReranker, ScriptedModel, fake_settings

pytestmark = pytest.mark.db

REWRITE = {"language": "de", "queries": ["Folgen Nichtvorlage Unterlagen Schätzung"]}
DRAFT = {"answer": "Das Finanzamt kann schätzen [1].", "cited": [1], "answerable": True,
         "confidence": "high"}  # fmt: skip
REFUSAL = {"answer": "Dazu enthalten die Quellen keine Angaben.", "cited": [],
           "answerable": False, "confidence": "low"}  # fmt: skip
VERDICT = {"faithfulness": 5, "faithfulness_reason": "ok", "relevance": 4,
           "relevance_reason": "ok"}  # fmt: skip


def context(tmp: Path, db_url: str, mode: Mode) -> EvalContext:
    s = fake_settings(tmp, database_url=db_url)
    ctx = EvalContext(
        s,
        ChunkStore(db_url),
        InMemoryUsageStore(),
        tmp / "cache",
        mode=mode,
        exact_search=True,
    )
    inner_emb = FakeEmbedder() if mode == "record" else None
    inner_rr = KeywordReranker() if mode == "record" else None
    assert ctx._query_cache is not None and ctx._rerank_cache is not None
    ctx._embedders["local"] = CachingEmbedder(
        inner_emb, ctx._query_cache, model_name="fake-embedder", mode=mode
    )
    ctx._reranker = CachingReranker(inner_rr, ctx._rerank_cache, model_name="kw", mode=mode)
    return ctx


def clients(tmp: Path, ctx: EvalContext, gen: ScriptedModel, judge: ScriptedModel,
            cache_only: bool) -> tuple[LLMClient, LLMClient]:  # fmt: skip
    cache = ResponseCache(tmp / "cache" / "llm")
    s = ctx.settings
    g = LLMClient(s, ctx.usage, cache=cache, model_factory=gen.model, cache_only=cache_only)
    j = LLMClient(s, ctx.usage, cache=cache, model_factory=judge.model, cache_only=cache_only)
    return g, j


def test_record_then_replay_gives_identical_results(database_url: str, tmp_path: Path) -> None:
    apply_migrations(database_url)
    items = [i for i in load_golden() if i.id in ("q005", "q061")]  # answerable + unanswerable
    index = f"test_gate_{uuid.uuid4().hex[:8]}"
    cfg = GridConfig("section_1600", "local", True, index_name=index)

    # --- record --------------------------------------------------------------
    rec = context(tmp_path, database_url, "record")
    gen = ScriptedModel(REWRITE, DRAFT, REWRITE, REFUSAL)
    judge = ScriptedModel(VERDICT, VERDICT)
    g, j = clients(tmp_path, rec, gen, judge, cache_only=False)
    try:
        asyncio.run(ensure_index(rec, index, "section_1600", "local"))
        recorded = summarise_answers(asyncio.run(run_answers(rec, items, cfg, g, j)))
        rec.save()
        assert gen.calls == 4 and judge.calls == 2
        assert recorded["refusal_accuracy"] == 1.0

        # --- replay (fresh index, models that must never be called) -----------
        rec.store.drop_index(index)
        rep = context(tmp_path, database_url, "replay")
        boom = ScriptedModel(RuntimeError("model called during replay"))
        g2, j2 = clients(tmp_path, rep, boom, boom, cache_only=True)
        asyncio.run(ensure_index(rep, index, "section_1600", "local"))
        replayed = summarise_answers(asyncio.run(run_answers(rep, items, cfg, g2, j2)))
        assert replayed == recorded
        assert boom.calls == 0

        # A changed question is a cache miss, not a silent model call.
        changed = [items[0].model_copy(update={"question": "Eine ganz andere Frage?"})]
        with pytest.raises(CacheMissError):
            asyncio.run(run_answers(rep, changed, cfg, g2, j2))
    finally:
        ChunkStore(database_url).drop_index(index)
