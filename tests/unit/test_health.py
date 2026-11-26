from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from letterlens import __version__, db
from letterlens.api.main import create_app


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def test_health_is_liveness_only(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(_url: str) -> bool:
        raise AssertionError("/health must not touch the database")

    monkeypatch.setattr(db, "ping", _boom)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": __version__}


def test_ready_ok_when_db_up(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "ping", lambda _url: True)
    r = client.get("/health/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "database": "ok"}


def test_ready_503_when_db_down(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "ping", lambda _url: False)
    r = client.get("/health/ready")
    assert r.status_code == 503
    assert r.json() == {"status": "not_ready", "database": "unavailable"}
