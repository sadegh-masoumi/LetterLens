"""Per-user letter store (Postgres). Only the owner can read a letter back."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from psycopg.types.json import Jsonb

from letterlens.db import connect
from letterlens.letters.models import Brief


@dataclass(frozen=True)
class StoredLetter:
    id: uuid.UUID
    owner: str
    filename: str
    text: str
    brief: Brief
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class LetterStore(Protocol):
    def save(self, *, owner: str, filename: str, text: str, brief: Brief) -> uuid.UUID: ...
    def get(self, letter_id: uuid.UUID, *, owner: str) -> StoredLetter | None: ...
    def recent(self, *, owner: str, limit: int = 10) -> list[StoredLetter]: ...


class InMemoryLetterStore:
    def __init__(self) -> None:
        self.letters: dict[uuid.UUID, StoredLetter] = {}

    def save(self, *, owner: str, filename: str, text: str, brief: Brief) -> uuid.UUID:
        lid = uuid.uuid4()
        self.letters[lid] = StoredLetter(lid, owner, filename, text, brief)
        return lid

    def get(self, letter_id: uuid.UUID, *, owner: str) -> StoredLetter | None:
        letter = self.letters.get(letter_id)
        return letter if letter is not None and letter.owner == owner else None

    def recent(self, *, owner: str, limit: int = 10) -> list[StoredLetter]:
        mine = [lt for lt in self.letters.values() if lt.owner == owner]
        return sorted(mine, key=lambda lt: lt.created_at, reverse=True)[:limit]


class PostgresLetterStore:
    def __init__(self, database_url: str) -> None:
        self._url = database_url

    def save(self, *, owner: str, filename: str, text: str, brief: Brief) -> uuid.UUID:
        with connect(self._url) as conn:
            row = conn.execute(
                "INSERT INTO letters (owner, filename, text, brief) VALUES (%s, %s, %s, %s) "
                "RETURNING id",
                (owner, filename, text, Jsonb(brief.model_dump(mode="json"))),
            ).fetchone()
        assert row is not None
        return row[0]

    def get(self, letter_id: uuid.UUID, *, owner: str) -> StoredLetter | None:
        # The owner check is part of the query: another user's id simply does not exist.
        with connect(self._url) as conn:
            row = conn.execute(
                "SELECT id, owner, filename, text, brief, created_at FROM letters "
                "WHERE id = %s AND owner = %s",
                (letter_id, owner),
            ).fetchone()
        if row is None:
            return None
        return StoredLetter(row[0], row[1], row[2], row[3], Brief.model_validate(row[4]), row[5])

    def recent(self, *, owner: str, limit: int = 10) -> list[StoredLetter]:
        with connect(self._url) as conn:
            rows = conn.execute(
                "SELECT id, owner, filename, text, brief, created_at FROM letters "
                "WHERE owner = %s ORDER BY created_at DESC LIMIT %s",
                (owner, limit),
            ).fetchall()
        return [
            StoredLetter(r[0], r[1], r[2], r[3], Brief.model_validate(r[4]), r[5]) for r in rows
        ]
