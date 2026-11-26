from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic_ai import Embedder
from pydantic_ai.embeddings.test import TestEmbeddingModel

from letterlens.ingestion.embedders import GeminiEmbedder, LocalEmbedder, make_embedder
from letterlens.llm.usage import InMemoryUsageStore
from tests.fakes import fake_settings


def test_gemini_embedder_batches_and_logs_usage(tmp_path: Path) -> None:
    store = InMemoryUsageStore()
    fake = Embedder(TestEmbeddingModel(dimensions=1024))
    emb = GeminiEmbedder(fake_settings(tmp_path), store, embedder=fake)
    vecs = asyncio.run(emb.embed_documents([f"text {i}" for i in range(GeminiEmbedder.BATCH + 3)]))
    assert len(vecs) == GeminiEmbedder.BATCH + 3 and len(vecs[0]) == 1024
    assert [r.purpose for r in store.records] == ["embed_document", "embed_document"]
    assert len(asyncio.run(emb.embed_query("frage"))) == 1024


def test_gemini_embedder_respects_budget(tmp_path: Path) -> None:
    from letterlens.llm.usage import BudgetExceededError

    store = InMemoryUsageStore()
    fake = Embedder(TestEmbeddingModel(dimensions=1024))
    emb = GeminiEmbedder(fake_settings(tmp_path, daily_token_budget=1), store, embedder=fake)
    asyncio.run(emb.embed_query("erste Anfrage mit mehreren Tokens"))
    with pytest.raises(BudgetExceededError):
        asyncio.run(emb.embed_query("zweite"))


def test_offline_mode_forces_local_embedder(tmp_path: Path) -> None:
    s = fake_settings(tmp_path, offline_mode=True, embedder="gemini")
    assert isinstance(make_embedder(s, InMemoryUsageStore()), LocalEmbedder)
