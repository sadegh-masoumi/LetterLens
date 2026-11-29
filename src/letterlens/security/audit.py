"""Audit log: an append-only record of security-relevant events.

What gets stored is chosen for an auditor, not for debugging: who (user), when,
with which model and prompt versions, a *hash* of the input (never the input
itself: no personal data in the log), what each guardrail decided, which tools
ran, and which actions a human approved or rejected.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from psycopg.types.json import Jsonb

from letterlens.db import connect
from letterlens.observability.logging import request_id_var

log = logging.getLogger(__name__)


def sha256(data: str | bytes) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


@dataclass
class AuditEvent:
    event: str
    user_id: str | None
    outcome: str
    model_ids: list[str] = field(default_factory=list)
    prompt_versions: list[str] = field(default_factory=list)
    input_sha256: str | None = None
    guardrails: dict[str, Any] = field(default_factory=dict)
    tools_called: list[str] = field(default_factory=list)
    approval: dict[str, Any] | None = None
    request_id: str | None = field(default_factory=request_id_var.get)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class AuditLog(Protocol):
    def record(self, event: AuditEvent) -> None: ...
    def count_today(self, *, user_id: str, event: str) -> int: ...


class InMemoryAuditLog:
    def __init__(self) -> None:
        self.events: list[AuditEvent] = []

    def record(self, event: AuditEvent) -> None:
        self.events.append(event)

    def count_today(self, *, user_id: str, event: str) -> int:
        today = datetime.now(UTC).date()
        return sum(
            1
            for e in self.events
            if e.user_id == user_id and e.event == event and e.created_at.date() == today
        )


class PostgresAuditLog:
    def __init__(self, database_url: str) -> None:
        self._url = database_url

    def record(self, event: AuditEvent) -> None:
        try:
            with connect(self._url) as conn:
                conn.execute(
                    """
                    INSERT INTO audit_log (created_at, request_id, user_id, event, model_ids,
                        prompt_versions, input_sha256, guardrails, tools_called, approval, outcome)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        event.created_at,
                        event.request_id,
                        event.user_id,
                        event.event,
                        event.model_ids,
                        event.prompt_versions,
                        event.input_sha256,
                        Jsonb(event.guardrails),
                        Jsonb(event.tools_called),
                        Jsonb(event.approval) if event.approval is not None else None,
                        event.outcome,
                    ),
                )
        except Exception:
            # An audit write must never be silently lost: make it loud in the logs.
            log.exception("AUDIT LOG WRITE FAILED for event %s", event.event)
            raise

    def count_today(self, *, user_id: str, event: str) -> int:
        with connect(self._url) as conn:
            row = conn.execute(
                "SELECT count(*) FROM audit_log WHERE user_id = %s AND event = %s "
                "AND created_at >= date_trunc('day', now())",
                (user_id, event),
            ).fetchone()
        return int(row[0]) if row else 0
