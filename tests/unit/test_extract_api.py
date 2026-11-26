from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic_ai import ModelServerError

from letterlens.api.letters import get_llm_client
from letterlens.api.main import create_app
from letterlens.llm.client import LLMClient
from tests.fakes import REFERENCE_BRIEF, ScriptedModel, fake_settings, make_client

LETTER = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "letters" / "letter_001.pdf"


def api_with(client: LLMClient) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_llm_client] = lambda: client
    return TestClient(app)


def upload(api: TestClient, data: bytes, name: str = "brief.pdf") -> Any:
    # TestClient returns an httpx2 Response (transitive dependency); keep the type loose.
    return api.post("/letters/extract", files={"file": (name, data, "application/pdf")})


def test_extract_returns_brief_and_meta(tmp_path: Path) -> None:
    api = api_with(make_client(tmp_path, ScriptedModel(REFERENCE_BRIEF)))
    r = upload(api, LETTER.read_bytes())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["brief"]["frist"] == "2026-12-15"
    assert body["meta"]["prompt"] == "extract_letter.v1"
    assert body["meta"]["cached"] is False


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
    # Use the real dependency (no override), with settings that lack a model ID.
    monkeypatch.setattr(
        "letterlens.api.letters.get_settings", lambda: fake_settings(tmp_path, llm_model_dev="")
    )
    api = TestClient(create_app())
    r = upload(api, LETTER.read_bytes())
    assert r.status_code == 503
    assert r.json()["error"] == "llm_not_configured"
