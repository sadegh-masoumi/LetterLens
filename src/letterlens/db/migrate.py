"""Apply plain-SQL migrations from `migrations/` in filename order.

Each file runs once, inside its own transaction, and is recorded in
`schema_migrations` with a checksum. Editing an already-applied file is an
error: write a new migration instead.

Usage: `python -m letterlens.db.migrate` (or `make migrate`).
"""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

from letterlens.config import get_settings
from letterlens.db import connect

log = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "migrations"
# Arbitrary constant: serialises concurrent `migrate` runs (e.g. two containers).
_ADVISORY_LOCK_ID = 7_412_001

_BOOKKEEPING_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     text PRIMARY KEY,
    checksum    text NOT NULL,
    applied_at  timestamptz NOT NULL DEFAULT now()
)
"""


class MigrationError(RuntimeError):
    pass


def _checksum(sql: str) -> str:
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()


def apply_migrations(database_url: str, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply pending migrations and return the versions that were applied."""
    files = sorted(migrations_dir.glob("*.sql"))
    applied_now: list[str] = []

    with connect(database_url) as conn:
        conn.execute(_BOOKKEEPING_SQL)
        conn.execute("SELECT pg_advisory_lock(%s)", (_ADVISORY_LOCK_ID,))
        conn.commit()
        try:
            done: dict[str, str] = dict(
                conn.execute("SELECT version, checksum FROM schema_migrations").fetchall()
            )
            for path in files:
                version, sql = path.stem, path.read_text(encoding="utf-8")
                checksum = _checksum(sql)
                if version in done:
                    if done[version] != checksum:
                        raise MigrationError(
                            f"{path.name} was changed after it was applied; "
                            "add a new migration instead of editing it."
                        )
                    continue
                with conn.transaction():
                    conn.execute(sql.encode())  # trusted file from the repo, no parameters
                    conn.execute(
                        "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)",
                        (version, checksum),
                    )
                log.info("applied %s", path.name)
                applied_now.append(version)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (_ADVISORY_LOCK_ID,))
            conn.commit()

    return applied_now


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    applied = apply_migrations(get_settings().database_url)
    print(f"applied {len(applied)} migration(s): {', '.join(applied) or 'none pending'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
