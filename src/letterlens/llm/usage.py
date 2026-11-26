"""Usage records, the daily token budget and where they are stored.

Every call through `LLMClient` produces one `UsageRecord`. The store answers
one question for the budget guard: "how many tokens did we use today?".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal, Protocol

from letterlens.db import connect


class BudgetExceededError(RuntimeError):
    """Raised *before* a call when today's token usage already reached the budget."""


@dataclass(frozen=True)
class UsageRecord:
    provider: str
    model: str
    purpose: str
    prompt_tag: str
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None
    latency_ms: int
    cached: bool
    attempts: int
    status: Literal["ok", "error"]
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class UsageStore(Protocol):
    def record(self, rec: UsageRecord) -> None: ...
    def tokens_used_today(self) -> int: ...


def _start_of_today_utc() -> datetime:
    now = datetime.now(UTC)
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


class InMemoryUsageStore:
    """For tests and for scripts that run without a database."""

    def __init__(self) -> None:
        self.records: list[UsageRecord] = []

    def record(self, rec: UsageRecord) -> None:
        self.records.append(rec)

    def tokens_used_today(self) -> int:
        start = _start_of_today_utc()
        return sum(r.total_tokens for r in self.records if r.created_at >= start)


class PostgresUsageStore:
    def __init__(self, database_url: str) -> None:
        self._url = database_url

    def record(self, rec: UsageRecord) -> None:
        with connect(self._url) as conn:
            conn.execute(
                """
                INSERT INTO llm_calls (created_at, provider, model, purpose, prompt_tag,
                    input_tokens, output_tokens, cost_usd, latency_ms, cached, attempts, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    rec.created_at,
                    rec.provider,
                    rec.model,
                    rec.purpose,
                    rec.prompt_tag,
                    rec.input_tokens,
                    rec.output_tokens,
                    rec.cost_usd,
                    rec.latency_ms,
                    rec.cached,
                    rec.attempts,
                    rec.status,
                ),
            )

    def tokens_used_today(self) -> int:
        with connect(self._url) as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(input_tokens + output_tokens), 0) FROM llm_calls "
                "WHERE created_at >= %s",
                (_start_of_today_utc(),),
            ).fetchone()
        return int(row[0]) if row else 0
