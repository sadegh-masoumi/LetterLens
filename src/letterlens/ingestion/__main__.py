"""Ingestion CLI.

    python -m letterlens.ingestion --index section_800                 # public corpus, bge-m3
    python -m letterlens.ingestion --index section_800_gemini          # same, Gemini embeddings
    python -m letterlens.ingestion --index section_800 --owner alice --path some/dir/

Index names encode the configuration: `<chunker spec>[_gemini]`, e.g.
`section_800`, `recursive_800_100`, `fixed_500_50_gemini`.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

from letterlens import db
from letterlens.config import get_settings
from letterlens.ingestion.chunkers import Chunker, chunker_from_name
from letterlens.ingestion.documents import Document, load_pdf_file, load_public_document
from letterlens.ingestion.embedders import EmbedderKind, make_embedder
from letterlens.ingestion.pipeline import ingest
from letterlens.ingestion.sources import load_sources
from letterlens.ingestion.store import ChunkStore
from letterlens.llm.usage import PostgresUsageStore


def parse_index_name(name: str) -> tuple[Chunker, EmbedderKind]:
    if name.endswith("_gemini"):
        return chunker_from_name(name.removesuffix("_gemini")), "gemini"
    return chunker_from_name(name), "local"


def _public_docs() -> list[Document]:
    docs = []
    for s in load_sources():
        if not s.confirmed:
            continue
        if not s.raw_path.exists():
            raise SystemExit(f"{s.raw_path} missing: run `make fetch` first")
        docs.append(load_public_document(s))
    return docs


async def run(index: str, owner: str, path: Path | None, prune: bool) -> int:
    s = get_settings()
    if not db.ping(s.database_url):
        print("Postgres not reachable (make up)", file=sys.stderr)
        return 2
    chunker, kind = parse_index_name(index)
    embedder = make_embedder(s, PostgresUsageStore(s.database_url), kind)
    vault = None
    if owner == "public":
        docs = _public_docs()
    else:
        if path is None:
            raise SystemExit("--path is required for a non-public owner")
        files = sorted(path.glob("*.pdf")) if path.is_dir() else [path]
        docs = [load_pdf_file(f, owner=owner) for f in files]
        from letterlens.security.vault import PostgresPiiVault  # noqa: PLC0415

        vault = PostgresPiiVault(s.database_url, s.pii_spacy_model)  # owner docs are masked

    t0 = time.monotonic()
    stats = await ingest(
        ChunkStore(s.database_url),
        index=index,
        chunker=chunker,
        embedder=embedder,
        docs=docs,
        owner=owner,
        prune=prune,
        pii_vault=vault,
    )
    print(
        f"index {index} ({chunker.name}, {embedder.model_name}) owner={owner}: "
        f"{len(docs)} docs ({stats.docs_changed} changed, {stats.docs_unchanged} unchanged, "
        f"{stats.docs_removed} removed); chunks +{stats.chunks_added} "
        f"-{stats.chunks_deleted} ={stats.chunks_kept}; quarantined paragraphs: "
        f"{stats.paragraphs_quarantined}; in {time.monotonic() - t0:.1f}s"
    )
    return 0


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Ingest documents into a named index")
    p.add_argument("--index", default=get_settings().default_index)
    p.add_argument("--owner", default="public")
    p.add_argument("--path", type=Path)
    p.add_argument("--no-prune", action="store_true", help="keep documents not in the input")
    a = p.parse_args()
    return asyncio.run(run(a.index, a.owner, a.path, prune=not a.no_prune))


if __name__ == "__main__":
    sys.exit(main())
