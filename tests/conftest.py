from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from letterlens import db
from letterlens.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    """Settings are cached per process; make every test see its own env."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def database_url() -> str:
    """URL of a running Postgres. Skips locally if none is up; fails in CI."""
    url = Settings().database_url
    if not db.ping(url):
        msg = f"Postgres not reachable at {url} (run `make up`)"
        if os.environ.get("CI"):
            pytest.fail(msg)
        pytest.skip(msg)
    return url
