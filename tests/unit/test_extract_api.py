from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai import ModelServerError

from letterlens.api.deps import get_letter_store, get_llm_client
from letterlens.api.main import create_app
from letterlens.letters.store import InMemoryLetterStore
from letterlens.llm.client import LLMClient
from tests.fakes import (
    REFERENCE_BRIEF,
    ScriptedModel,
    fake_settings,
    make_client,
    override_security,
)

LETTER = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "letters" / "letter_001.pdf"
ALICE = {"X-User-Id": "alice"}


def api_with(client: LLMClient, letters: InMemoryLetterStore | None = None) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: client
    store = letters if letters is not None else InMemoryLetterStore()
    app.dependency_overrides[get_letter_store] = lambda: store
    override_security(app)
    return TestClient(app)


def upload(api: TestClient, data: bytes, name: str = "brief.pdf", headers: Any = ALICE) -> Any:
    # TestClient returns an httpx2 Response (transitive dependency); keep the type loose.
    return api.post(
        "/letters/extract", files={"file": (name, data, "application/pdf")}, headers=headers
    )


def test_extract_returns_brief_meta_and_stores_letter(tmp_path: Path) -> None:
    letters = InMemoryLetterStore()
    api = api_with(make_client(tmp_path, ScriptedModel(REFERENCE_BRIEF)), letters)
    r = upload(api, LETTER.read_bytes())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["brief"]["frist"] == "2026-12-15"
    assert body["meta"]["prompt"] == "extract_letter.v1"
    stored = next(iter(letters.letters.values()))
    assert str(stored.id) == body["letter_id"] and stored.owner == "alice"


@pytest.mark.parametrize(
    ("headers", "code"),
    [({}, 401), ({"X-User-Id": "public"}, 400), ({"X-User-Id": "Robert'); DROP"}, 400)],
)
def test_user_header_required_and_validated(tmp_path: Path, headers: Any, code: int) -> None:
    api = api_with(make_client(tmp_path, ScriptedModel(REFERENCE_BRIEF)))
    assert upload(api, LETTER.read_bytes(), headers=headers).status_code == code


def test_non_pdf_is_422(tmp_path: Path) -> None:
    api = api_with(make_client(tmp_path, ScriptedModel(REFERENCE_BRIEF)))
    r = upload(api, b"just text", "brief.txt")
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_pdf"


def test_too_large_is_413(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    api = api_with(make_client(tmp_path, ScriptedModel(REFERENCE_BRIEF)))
    r = upload(api, b"%PDF-" + b"0" * (1024 * 1024 + 10))
    assert r.status_code == 413


def test_budget_exhausted_is_429(tmp_path: Path) -> None:
    client = make_client(tmp_path, ScriptedModel(REFERENCE_BRIEF), daily_token_budget=1)
    api = api_with(client)
    assert upload(api, LETTER.read_bytes()).status_code == 200  # spends > 1 token
    r = upload(api, LETTER.read_bytes())
    assert r.status_code == 429
    assert r.json()["error"] == "token_budget_exceeded"


def test_provider_failure_is_502_without_internals(tmp_path: Path) -> None:
    scripted = ScriptedModel(ModelServerError("test-model", "internal secret detail"))
    api = api_with(make_client(tmp_path, scripted, sleeps=[], llm_max_retries=0))
    r = upload(api, LETTER.read_bytes())
    assert r.status_code == 502
    assert r.json()["error"] == "llm_provider_error"
    assert "secret detail" not in r.text


def test_missing_model_config_is_503(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Use the real LLM dependency (no override), with settings that lack a model ID.
    monkeypatch.setattr(
        "letterlens.api.deps.get_settings", lambda: fake_settings(tmp_path, llm_model_dev="")
    )
    app = create_app()
    app.dependency_overrides[get_letter_store] = InMemoryLetterStore
    override_security(app)
    r = upload(TestClient(app), LETTER.read_bytes())
    assert r.status_code == 503
    assert r.json()["error"] == "llm_not_configured"
