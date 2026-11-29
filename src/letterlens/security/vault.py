"""Per-user PII vault: the only place where real personal values are stored.

`mask(owner, text)` masks with the user's existing tokens and persists new ones
in one step. In Postgres this runs under a per-user advisory lock, so two
concurrent uploads of the same user cannot hand out the same token number for
different values.
"""

from __future__ import annotations

import threading
from typing import Protocol

from letterlens.db import connect
from letterlens.guardrails.pii import ENTITY_TOKENS, MaskResult, PiiMapping, mask

_ENTITIES = set(ENTITY_TOKENS.values())


def _entity(token: str) -> str:
    return token.strip("<>").rsplit("_", 1)[0]


class PiiVault(Protocol):
    spacy_model: str

    def mask(self, owner: str, text: str) -> MaskResult: ...
    def mapping(self, owner: str) -> PiiMapping: ...


class InMemoryPiiVault:
    def __init__(self, spacy_model: str = "de_core_news_lg") -> None:
        self.spacy_model = spacy_model
        self._maps: dict[str, PiiMapping] = {}
        self._lock = threading.Lock()

    def mask(self, owner: str, text: str) -> MaskResult:
        with self._lock:
            m = self._maps.setdefault(owner, PiiMapping())
            return mask(text, mapping=m, spacy_model=self.spacy_model)

    def mapping(self, owner: str) -> PiiMapping:
        return PiiMapping(dict(self._maps.get(owner, PiiMapping()).tokens))


class PostgresPiiVault:
    def __init__(self, database_url: str, spacy_model: str = "de_core_news_lg") -> None:
        self._url = database_url
        self.spacy_model = spacy_model

    @staticmethod
    def _load(conn: object, owner: str) -> PiiMapping:
        rows = conn.execute(  # type: ignore[attr-defined]
            "SELECT token, value FROM pii_vault WHERE owner = %s", (owner,)
        ).fetchall()
        return PiiMapping({r[0]: r[1] for r in rows})

    def mask(self, owner: str, text: str) -> MaskResult:
        with connect(self._url) as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"pii_vault:{owner}",))
            mapping = self._load(conn, owner)
            known = set(mapping.tokens)
            result = mask(text, mapping=mapping, spacy_model=self.spacy_model)
            new = [(t, v) for t, v in result.mapping.tokens.items() if t not in known]
            if new:
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO pii_vault (owner, token, entity, value) "
                        "VALUES (%s, %s, %s, %s)",
                        [(owner, t, _entity(t), v) for t, v in new],
                    )
        return result

    def mapping(self, owner: str) -> PiiMapping:
        with connect(self._url) as conn:
            return self._load(conn, owner)
