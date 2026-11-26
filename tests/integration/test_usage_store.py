from __future__ import annotations

from decimal import Decimal

import pytest

from letterlens.db import connect
from letterlens.db.migrate import apply_migrations
from letterlens.llm.usage import PostgresUsageStore, UsageRecord

pytestmark = pytest.mark.db


def test_records_and_sums_todays_tokens(database_url: str) -> None:
    apply_migrations(database_url)
    store = PostgresUsageStore(database_url)
    before = store.tokens_used_today()
    rec = UsageRecord(
        provider="gemini",
        model="test-model",
        purpose="integration-test",
        prompt_tag="t.v1",
        input_tokens=100,
        output_tokens=23,
        cost_usd=Decimal("0.000123"),
        latency_ms=5,
        cached=False,
        attempts=1,
        status="ok",
    )
    try:
        store.record(rec)
        assert store.tokens_used_today() == before + 123
    finally:
        with connect(database_url) as conn:
            conn.execute("DELETE FROM llm_calls WHERE purpose = 'integration-test'")
