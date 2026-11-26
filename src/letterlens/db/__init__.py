"""Database access helpers (psycopg 3). Kept small on purpose: SQL stays visible."""

from __future__ import annotations

import psycopg


def connect(database_url: str, *, timeout_s: int = 3) -> psycopg.Connection:
    """Open a new connection. Callers own it (use as a context manager)."""
    return psycopg.connect(database_url, connect_timeout=timeout_s)


def ping(database_url: str) -> bool:
    """Return True if the database answers `SELECT 1`."""
    try:
        with connect(database_url, timeout_s=2) as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.Error:
        return False
