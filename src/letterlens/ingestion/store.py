"""SQL for indexes, documents and chunks (psycopg 3 + pgvector adapter)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from letterlens.db import connect
from letterlens.ingestion.chunkers import Chunk


class IndexMismatchError(ValueError):
    """An index exists with another embedding model; vectors must not be mixed."""


@dataclass(frozen=True)
class StoredChunk:
    id: int
    index_name: str
    source: str
    owner: str
    page: int | None
    section: str | None
    chunk_no: int
    content: str


class ChunkStore:
    def __init__(self, database_url: str) -> None:
        self._url = database_url

    @contextmanager
    def connection(self) -> Iterator[psycopg.Connection]:
        with connect(self._url) as conn:
            register_vector(conn)  # numpy arrays <-> vector columns
            yield conn

    # --- indexes ---------------------------------------------------------------

    def ensure_index(self, name: str, *, chunker: str, embed_model: str, dims: int) -> None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT chunker, embed_model, dims FROM indexes WHERE name = %s", (name,)
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO indexes (name, chunker, embed_model, dims) "
                    "VALUES (%s, %s, %s, %s)",
                    (name, chunker, embed_model, dims),
                )
            elif (row[1], row[2]) != (embed_model, dims) or row[0] != chunker:
                raise IndexMismatchError(
                    f"index {name!r} was built with {row[0]} + {row[1]} ({row[2]} dims); "
                    f"refusing to add {chunker} + {embed_model} ({dims} dims). "
                    "Use a new index name."
                )

    def index_info(self, name: str) -> tuple[str, str, int] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT chunker, embed_model, dims FROM indexes WHERE name = %s", (name,)
            ).fetchone()
        return None if row is None else (row[0], row[1], row[2])

    def drop_index(self, name: str) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM indexes WHERE name = %s", (name,))

    # --- documents ---------------------------------------------------------------

    def document_hash(
        self, conn: psycopg.Connection, index: str, owner: str, source: str
    ) -> str | None:
        row = conn.execute(
            "SELECT content_hash FROM documents WHERE index_name=%s AND owner=%s AND source=%s",
            (index, owner, source),
        ).fetchone()
        return None if row is None else row[0]

    def document_id(
        self, conn: psycopg.Connection, index: str, owner: str, source: str
    ) -> int | None:
        row = conn.execute(
            "SELECT id FROM documents WHERE index_name=%s AND owner=%s AND source=%s",
            (index, owner, source),
        ).fetchone()
        return None if row is None else int(row[0])

    def upsert_document(
        self, conn: psycopg.Connection, *, index: str, owner: str, source: str, title: str, h: str
    ) -> int:
        row = conn.execute(
            """
            INSERT INTO documents (index_name, owner, source, title, content_hash)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (index_name, owner, source)
            DO UPDATE SET title = EXCLUDED.title, content_hash = EXCLUDED.content_hash,
                          updated_at = now()
            RETURNING id
            """,
            (index, owner, source, title, h),
        ).fetchone()
        assert row is not None
        return int(row[0])

    def documents(self, index: str, owner: str) -> list[str]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT source FROM documents WHERE index_name=%s AND owner=%s ORDER BY source",
                (index, owner),
            ).fetchall()
        return [r[0] for r in rows]

    def delete_documents(self, index: str, owner: str, sources: Sequence[str]) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE index_name=%s AND owner=%s AND source = ANY(%s)",
                (index, owner, list(sources)),
            )
            return cur.rowcount

    # --- chunks --------------------------------------------------------------------

    def chunk_hashes(self, conn: psycopg.Connection, document_id: int) -> dict[str, int]:
        rows = conn.execute(
            "SELECT content_hash, id FROM chunks WHERE document_id = %s", (document_id,)
        ).fetchall()
        return {r[0]: int(r[1]) for r in rows}

    def insert_chunks(
        self,
        conn: psycopg.Connection,
        index: str,
        document_id: int,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (index_name, document_id, source, owner, lang, page, section,
                                    chunk_no, content, content_hash, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    (index, document_id, c.source, c.owner, c.lang, c.page, c.section,
                     c.chunk_no, c.content, c.content_hash, np.asarray(e, dtype=np.float32))
                    for c, e in zip(chunks, embeddings, strict=True)
                ],
            )  # fmt: skip

    def renumber(self, conn: psycopg.Connection, document_id: int, order: dict[str, int]) -> None:
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE chunks SET chunk_no = %s WHERE document_id = %s AND content_hash = %s",
                [(n, document_id, h) for h, n in order.items()],
            )

    def delete_chunks(self, conn: psycopg.Connection, ids: Sequence[int]) -> None:
        conn.execute("DELETE FROM chunks WHERE id = ANY(%s)", (list(ids),))

    def visible_owners(self, chunk_ids: list[int], *, user_id: str) -> dict[int, str]:
        """Owner of each chunk the user may see ('public' or user_id); others are absent.

        Used by the output guardrail: an independent re-check of every chunk that is
        about to be shown, whatever path retrieved it."""
        if not chunk_ids:
            return {}
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT id, owner FROM chunks WHERE id = ANY(%s) AND owner IN ('public', %s)",
                (list(chunk_ids), user_id),
            ).fetchall()
        return {int(r[0]): str(r[1]) for r in rows}

    def get_chunk(self, chunk_id: int, *, user_id: str) -> StoredChunk | None:
        """A chunk by id, only if it is public or owned by `user_id` (else None = 404)."""
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT id, index_name, source, owner, page, section, chunk_no, content
                FROM chunks WHERE id = %s AND owner IN ('public', %s)
                """,
                (chunk_id, user_id),
            ).fetchone()
        return None if row is None else StoredChunk(*row)
