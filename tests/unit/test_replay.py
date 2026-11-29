from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from letterlens.evaluation.replay import CachingEmbedder, CachingReranker, KVCache
from letterlens.letters.models import Brief
from letterlens.llm.cache import CacheMissError
from letterlens.prompts import Prompt
from tests.fakes import (
    REFERENCE_BRIEF,
    FakeEmbedder,
    KeywordReranker,
    ScriptedModel,
    make_client,
)


def test_embedder_record_then_replay(tmp_path: Path) -> None:
    cache = KVCache(tmp_path / "emb.json")
    rec = CachingEmbedder(FakeEmbedder(), cache, model_name="fake", mode="record")
    v1 = asyncio.run(rec.embed_queries(["Frist", "Säumniszuschlag"]))
    d1 = asyncio.run(rec.embed_documents(["§ 240 AO – Säumniszuschläge"]))
    cache.save()

    replay = CachingEmbedder(None, KVCache(tmp_path / "emb.json"), model_name="fake", mode="replay")
    assert np.allclose(asyncio.run(replay.embed_queries(["Frist", "Säumniszuschlag"])), v1)
    assert np.allclose(asyncio.run(replay.embed_documents(["§ 240 AO – Säumniszuschläge"])), d1)
    with pytest.raises(CacheMissError):
        asyncio.run(replay.embed_query("never seen"))


def test_query_and_document_keys_are_separate(tmp_path: Path) -> None:
    cache = KVCache(tmp_path / "emb.json")
    rec = CachingEmbedder(FakeEmbedder(), cache, model_name="fake")
    asyncio.run(rec.embed_documents(["gleicher Text"]))
    replay = CachingEmbedder(None, cache, model_name="fake", mode="replay")
    with pytest.raises(CacheMissError):  # Gemini embeds queries differently from documents
        asyncio.run(replay.embed_query("gleicher Text"))


def test_reranker_record_then_replay(tmp_path: Path) -> None:
    cache = KVCache(tmp_path / "rr.json")
    rec = CachingReranker(KeywordReranker(), cache, model_name="kw")
    s1 = asyncio.run(rec.score("Frist Einspruch", ["Einspruchsfrist ein Monat", "Miete"]))
    replay = CachingReranker(None, cache, model_name="kw", mode="replay")
    assert (
        asyncio.run(replay.score("Frist Einspruch", ["Einspruchsfrist ein Monat", "Miete"])) == s1
    )
    with pytest.raises(CacheMissError):
        asyncio.run(replay.score("andere Frage", ["Miete"]))


def test_llm_cache_only_mode(tmp_path: Path) -> None:
    prompt = Prompt("extract_letter", 1, "Extract.")
    scripted = ScriptedModel(REFERENCE_BRIEF)
    recorder = make_client(tmp_path, scripted, cache=True)
    asyncio.run(recorder.run_structured(prompt, "brief", Brief, purpose="x"))

    replayer = make_client(tmp_path, scripted, cache=True)
    replayer.cache_only = True
    out = asyncio.run(replayer.run_structured(prompt, "brief", Brief, purpose="x"))
    assert out.usage.cached and scripted.calls == 1
    with pytest.raises(CacheMissError):
        asyncio.run(replayer.run_structured(prompt, "other input", Brief, purpose="x"))
    assert scripted.calls == 1  # never called the model


def test_prune_keeps_only_used_entries(tmp_path: Path) -> None:
    from letterlens.llm.cache import CacheEntry, ResponseCache

    old = ResponseCache(tmp_path / "llm")
    old.put("a" * 64, CacheEntry({"x": 1}, 1, 1, 1))
    old.put("b" * 64, CacheEntry({"x": 2}, 1, 1, 1))
    new = ResponseCache(tmp_path / "llm")
    assert new.get("a" * 64) is not None
    assert new.prune() == 1
    assert new.get("b" * 64) is None and new.get("a" * 64) is not None

    kv = KVCache(tmp_path / "kv.json")
    kv.put("used", 1)
    kv.put("stale", 2)
    kv.save()
    kv2 = KVCache(tmp_path / "kv.json")
    kv2.get("used")
    assert kv2.prune() == 1
    kv2.save()
    assert KVCache(tmp_path / "kv.json").data == {"used": 1}
