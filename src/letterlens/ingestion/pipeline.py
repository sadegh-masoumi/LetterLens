"""Incremental ingestion: documents -> chunks -> embeddings -> Postgres.

Re-running ingestion is cheap:
* a document whose content hash is unchanged is skipped entirely;
* for a changed document, only chunks with a new `content_hash` are embedded;
  chunks that disappeared are deleted, unchanged ones are kept (renumbered);
* with `prune=True`, documents that are no longer in the source list are deleted.

Every document passes the ingestion guard first (sanitising, quarantine of
injected paragraphs, PII masking for non-public owners; see guardrails/pipeline.py).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from letterlens.config import Settings, get_settings
from letterlens.guardrails.pipeline import guard_document
from letterlens.ingestion.chunkers import Chunk, Chunker
from letterlens.ingestion.documents import Document
from letterlens.ingestion.embedders import Embedder
from letterlens.ingestion.store import ChunkStore

if TYPE_CHECKING:
    from letterlens.security.vault import PiiVault

log = logging.getLogger(__name__)


@dataclass
class IngestStats:
    docs_unchanged: int = 0
    docs_changed: int = 0
    docs_removed: int = 0
    chunks_added: int = 0
    chunks_kept: int = 0
    chunks_deleted: int = 0
    removed_sources: list[str] = field(default_factory=list)
    paragraphs_quarantined: int = 0


def _dedupe(chunks: list[Chunk]) -> list[Chunk]:
    seen: set[str] = set()
    out = []
    for c in chunks:
        if c.content_hash not in seen:
            seen.add(c.content_hash)
            out.append(c)
    return out


async def ingest(
    store: ChunkStore,
    *,
    index: str,
    chunker: Chunker,
    embedder: Embedder,
    docs: list[Document],
    owner: str,
    prune: bool = False,
    pii_vault: PiiVault | None = None,
    settings: Settings | None = None,
) -> IngestStats:
    if any(d.owner != owner for d in docs):
        raise ValueError("all documents of one ingest run must have the same owner")
    store.ensure_index(
        index, chunker=chunker.name, embed_model=embedder.model_name, dims=embedder.dims
    )
    stats = IngestStats()
    s = settings or get_settings()

    for raw_doc in docs:
        doc, report = guard_document(raw_doc, s, vault=pii_vault)
        stats.paragraphs_quarantined += len(report.quarantined)
        doc_hash = doc.content_hash
        with store.connection() as conn:
            if store.document_hash(conn, index, owner, doc.source) == doc_hash:
                stats.docs_unchanged += 1
                continue

        chunks = _dedupe(chunker.chunk(doc))
        with store.connection() as conn:
            existing_id = store.document_id(conn, index, owner, doc.source)
            existing = store.chunk_hashes(conn, existing_id) if existing_id else {}

        new = [c for c in chunks if c.content_hash not in existing]
        wanted = {c.content_hash for c in chunks}
        stale = [cid for h, cid in existing.items() if h not in wanted]
        vectors = await embedder.embed_documents([c.content for c in new]) if new else []

        # One transaction per document: either the new state is complete or nothing changed.
        with store.connection() as conn, conn.transaction():
            doc_id = store.upsert_document(
                conn, index=index, owner=owner, source=doc.source, title=doc.title, h=doc_hash
            )
            store.delete_chunks(conn, stale)
            store.insert_chunks(conn, index, doc_id, new, vectors)
            store.renumber(conn, doc_id, {c.content_hash: c.chunk_no for c in chunks})

        stats.docs_changed += 1
        stats.chunks_added += len(new)
        stats.chunks_deleted += len(stale)
        stats.chunks_kept += len(chunks) - len(new)
        log.info("%s: +%d chunks, -%d, =%d", doc.source, len(new), len(stale),
                 len(chunks) - len(new))  # fmt: skip

    if prune:
        current = {d.source for d in docs}
        gone = [s for s in store.documents(index, owner) if s not in current]
        if gone:
            stats.docs_removed = store.delete_documents(index, owner, gone)
            stats.removed_sources = gone
    return stats
