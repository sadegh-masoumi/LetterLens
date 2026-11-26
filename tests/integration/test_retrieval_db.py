"""Retrieval against real Postgres + pgvector (fake embedder, no model download)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterator

import pytest

from letterlens.db.migrate import apply_migrations
from letterlens.ingestion.chunkers import SectionChunker
from letterlens.ingestion.documents import Document, Segment
from letterlens.ingestion.pipeline import IngestStats, ingest
from letterlens.ingestion.store import ChunkStore, IndexMismatchError
from letterlens.letters.models import Brief
from letterlens.letters.store import PostgresLetterStore
from letterlens.retrieval.retriever import HybridRetriever, RetrieverConfig
from tests.fakes import REFERENCE_BRIEF, FakeEmbedder, KeywordReranker

pytestmark = pytest.mark.db

SECRET = "Geheimes Mietkonto Zahlung Kaution Wohnung Alice Beispielstraße"


def doc(source: str, owner: str, *texts: str) -> Document:
    return Document(
        source=source,
        title=source,
        owner=owner,
        segments=[Segment(t, section=f"§ {i}", heading=f"§ {i}") for i, t in enumerate(texts, 1)],
    )


@pytest.fixture
def index(database_url: str) -> Iterator[tuple[ChunkStore, str]]:
    apply_migrations(database_url)
    store = ChunkStore(database_url)
    name = f"test_{uuid.uuid4().hex[:10]}"
    yield store, name
    store.drop_index(name)  # cascades to documents and chunks


def run_ingest(store: ChunkStore, name: str, docs: list[Document], owner: str) -> IngestStats:
    return asyncio.run(
        ingest(
            store,
            index=name,
            chunker=SectionChunker(400),
            embedder=FakeEmbedder(),
            docs=docs,
            owner=owner,
            prune=True,
        )
    )


def retriever(store: ChunkStore, name: str) -> HybridRetriever:
    cfg = RetrieverConfig(index=name, k_vector=50, k_fts=50, top_n=50, rerank_candidates=50)
    return HybridRetriever(store, FakeEmbedder(), KeywordReranker(), cfg)


def test_user_b_never_retrieves_user_a_chunks(index: tuple[ChunkStore, str]) -> None:
    store, name = index
    run_ingest(store, name, [doc("ao", "public", "Kaution und Miete nach BGB.")], "public")
    run_ingest(store, name, [doc("alice_doc", "alice", SECRET)], "alice")
    run_ingest(store, name, [doc("bob_doc", "bob", "Bobs eigene Unterlagen.")], "bob")
    r = retriever(store, name)

    # Bob asks with Alice's exact words: vector AND keyword search would match it.
    res = asyncio.run(r.retrieve(SECRET, user_id="bob", alt_queries=[SECRET]))
    owners = {c.source for c in res.chunks}
    assert "alice_doc" not in owners
    assert owners <= {"ao", "bob_doc"}
    for stage, hits in res.stages.items():  # not even as an intermediate candidate
        with store.connection() as conn:
            ids = [h["id"] for h in hits]
            leaked = conn.execute(
                "SELECT count(*) FROM chunks WHERE id = ANY(%s) AND owner = 'alice'", (ids,)
            ).fetchone()
        assert leaked == (0,), f"alice chunk in stage {stage}"

    # Alice does see her own chunk (the filter is not just "public only").
    mine = asyncio.run(r.retrieve(SECRET, user_id="alice"))
    assert "alice_doc" in {c.source for c in mine.chunks}

    # Anonymous retrieval sees public chunks only.
    anon = asyncio.run(r.retrieve(SECRET, user_id=None))
    assert {c.source for c in anon.chunks} == {"ao"}


def test_get_chunk_enforces_owner(index: tuple[ChunkStore, str]) -> None:
    store, name = index
    run_ingest(store, name, [doc("alice_doc", "alice", SECRET)], "alice")
    with store.connection() as conn:
        row = conn.execute("SELECT id FROM chunks WHERE index_name = %s", (name,)).fetchone()
    assert row is not None
    assert store.get_chunk(row[0], user_id="alice") is not None
    assert store.get_chunk(row[0], user_id="bob") is None


def test_incremental_ingestion(index: tuple[ChunkStore, str]) -> None:
    store, name = index
    a = doc("a", "public", "Erster Paragraph über Fristen.", "Zweiter Paragraph über Zinsen.")
    b = doc("b", "public", "Dokument B über Einspruch.")
    s1 = run_ingest(store, name, [a, b], "public")
    assert (s1.docs_changed, s1.chunks_added) == (2, 3)

    s2 = run_ingest(store, name, [a, b], "public")  # nothing changed
    assert (s2.docs_unchanged, s2.chunks_added) == (2, 0)

    a2 = doc("a", "public", "Erster Paragraph über Fristen.", "Zweiter Paragraph, GEÄNDERT.")
    s3 = run_ingest(store, name, [a2], "public")  # one chunk changed, b removed
    assert s3.chunks_added == 1 and s3.chunks_deleted == 1 and s3.chunks_kept == 1
    assert s3.removed_sources == ["b"]
    assert store.documents(name, "public") == ["a"]


def test_refuses_to_mix_embedding_models(index: tuple[ChunkStore, str]) -> None:
    store, name = index
    store.ensure_index(name, chunker="section_400", embed_model="model-a", dims=1024)
    with pytest.raises(IndexMismatchError):
        store.ensure_index(name, chunker="section_400", embed_model="model-b", dims=1024)


def test_letter_store_is_per_owner(database_url: str) -> None:
    apply_migrations(database_url)
    letters = PostgresLetterStore(database_url)
    lid = letters.save(
        owner="alice-it", filename="b.pdf", text="t", brief=Brief.model_validate(REFERENCE_BRIEF)
    )
    got = letters.get(lid, owner="alice-it")
    assert got is not None and got.brief.absender == "Finanzamt Mainz"
    assert letters.get(lid, owner="bob-it") is None
    from letterlens.db import connect

    with connect(database_url) as conn:
        conn.execute("DELETE FROM letters WHERE id = %s", (lid,))
