"""Postgres PII vault and audit log (marker `db`)."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from letterlens.db import connect
from letterlens.security.audit import AuditEvent, PostgresAuditLog
from letterlens.security.vault import PostgresPiiVault

pytestmark = pytest.mark.db


def test_vault_is_per_user_and_consistent(database_url: str) -> None:
    vault = PostgresPiiVault(database_url, "de_core_news_sm")
    alice, bob = f"t-{uuid.uuid4().hex[:8]}", f"t-{uuid.uuid4().hex[:8]}"
    iban = "DE89 3704 0044 0532 0130 00"
    a1 = vault.mask(alice, f"IBAN: {iban}")
    a2 = vault.mask(alice, f"Noch einmal {iban}, und DE02 1203 0000 0000 2020 51.")
    b1 = vault.mask(bob, "IBAN: DE02 1203 0000 0000 2020 51")
    assert "<IBAN_1>" in a1.text and a2.text.count("<IBAN_1>") == 1 and "<IBAN_2>" in a2.text
    assert vault.mapping(alice).tokens == {
        "<IBAN_1>": iban,
        "<IBAN_2>": "DE02 1203 0000 0000 2020 51",
    }
    assert vault.mapping(bob).tokens == {"<IBAN_1>": "DE02 1203 0000 0000 2020 51"}
    assert "<IBAN_1>" in b1.text
    with connect(database_url) as conn:
        conn.execute("DELETE FROM pii_vault WHERE owner = ANY(%s)", ([alice, bob],))


def test_vault_concurrent_masking_gives_unique_tokens(database_url: str) -> None:
    vault = PostgresPiiVault(database_url, "de_core_news_sm")
    owner = f"t-{uuid.uuid4().hex[:8]}"
    emails = [f"person{i}@example.org" for i in range(6)]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda e: vault.mask(owner, f"Mail an {e}"), emails))
    tokens = vault.mapping(owner).tokens
    assert sorted(tokens.values()) == sorted(emails) and len(tokens) == 6
    with connect(database_url) as conn:
        conn.execute("DELETE FROM pii_vault WHERE owner = %s", (owner,))


def test_audit_log_records_and_counts(database_url: str) -> None:
    log = PostgresAuditLog(database_url)
    user = f"t-{uuid.uuid4().hex[:8]}"
    for _ in range(3):
        log.record(
            AuditEvent(
                event="action_executed",
                user_id=user,
                outcome="done",
                tools_called=["create_reminder"],
                approval={"approved": True},
            )
        )
    log.record(AuditEvent(event="chat", user_id=user, outcome="answered"))
    assert log.count_today(user_id=user, event="action_executed") == 3
    with connect(database_url) as conn:
        row = conn.execute(
            "SELECT tools_called, approval FROM audit_log WHERE user_id = %s LIMIT 1", (user,)
        ).fetchone()
        conn.execute("DELETE FROM audit_log WHERE user_id = %s", (user,))
    assert row is not None and row[0] == ["create_reminder"]
