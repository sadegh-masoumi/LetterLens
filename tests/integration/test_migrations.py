from __future__ import annotations

from pathlib import Path

import pytest

from letterlens.db import connect, ping
from letterlens.db.migrate import MigrationError, apply_migrations

pytestmark = pytest.mark.db


def test_ping(database_url: str) -> None:
    assert ping(database_url)


def test_migrations_are_idempotent(database_url: str) -> None:
    apply_migrations(database_url)  # first run may or may not apply anything
    assert apply_migrations(database_url) == []  # second run: nothing pending

    with connect(database_url) as conn:
        ext = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
    assert ext is not None, "pgvector extension should be installed"


def test_edited_migration_is_rejected(database_url: str, tmp_path: Path) -> None:
    version = "999_test_tamper"
    mig = tmp_path / f"{version}.sql"
    try:
        mig.write_text("SELECT 1;")
        assert apply_migrations(database_url, tmp_path) == [version]
        mig.write_text("SELECT 2;")
        with pytest.raises(MigrationError, match="changed after it was applied"):
            apply_migrations(database_url, tmp_path)
    finally:
        with connect(database_url) as conn:
            conn.execute("DELETE FROM schema_migrations WHERE version = %s", (version,))
