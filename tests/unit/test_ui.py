"""The Streamlit app, run headless with streamlit.testing (API replaced by a fake)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "src" / "letterlens" / "ui" / "app.py")

PENDING = {
    "thread_id": "t-1",
    "status": "awaiting_approval",
    "answer": "Bis 15.12.2026. Sonst Schätzung [ao_schaetzung, § 162 AO].",
    "citations": [{"chunk_id": 7, "label": "[ao_schaetzung, § 162 AO]"}],
    "sources": [
        {
            "chunk_id": 7,
            "source": "ao_schaetzung",
            "section": "§ 162 AO",
            "score": 0.9,
            "content": "§ 162 AO – Schätzung ...",
        }
    ],
    "pending_action": {
        "type": "create_reminder",
        "reminder_date": "2026-12-10",
        "reminder_title": "Frist Finanzamt",
        "deadline": "2026-12-15",
        "reason": "Frist nicht verpassen",
    },
    "action_result": None,
    "letter": None,
    "disclaimer": "x",
}
DONE = {
    **PENDING,
    "status": "answered",
    "pending_action": None,
    "answer": "Die Erinnerung für den 10.12.2026 wurde angelegt.",
    "action_result": {"status": "done"},
}


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, Any]]:
    calls: list[tuple[str, str, Any]] = []

    def request(method: str, url: str, **kwargs: Any) -> httpx.Response:
        path = url.split("8000", 1)[-1]
        calls.append((method, path, kwargs.get("headers")))
        body = DONE if path.endswith("/approve") else PENDING
        return httpx.Response(200, json=body, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", request)
    return calls


def test_chat_shows_approval_card_and_approve_resumes(fake_api: list[Any]) -> None:
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("keine Rechts- oder Steuerberatung" in w.value for w in at.warning)

    at.chat_input[0].set_value("Bis wann muss ich reagieren?").run()
    assert fake_api[-1][:2] == ("POST", "/chat")
    assert fake_api[-1][2] == {"X-User-Id": "alice"}
    assert any("Erinnerung anlegen" in s.value for s in at.subheader)
    assert at.chat_input[0].disabled  # no new message while an approval is pending

    next(b for b in at.button if b.label == "Approve").click().run()
    assert fake_api[-1][:2] == ("POST", "/threads/t-1/approve")
    assert any("wurde angelegt" in m.value for m in at.markdown)
    assert not any(b.label == "Approve" for b in at.button)


def test_api_down_shows_error_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    def down(*_: Any, **__: Any) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "request", down)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("Hallo").run()
    assert not at.exception
    assert any("not reachable" in e.value for e in at.error)


def test_reload_with_thread_in_url_restores_pending_approval(fake_api: list[Any]) -> None:
    # A browser reload is a fresh session: only the URL (?thread=…&user=…) survives.
    at = AppTest.from_file(APP, default_timeout=30)
    at.query_params["thread"] = "t-1"
    at.query_params["user"] = "alice"
    at.run()
    assert not at.exception
    assert ("GET", "/threads/t-1", {"X-User-Id": "alice"}) in fake_api
    assert any(b.label == "Approve" for b in at.button)


def test_thread_id_is_written_to_the_url(fake_api: list[Any]) -> None:
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("Bis wann?").run()
    assert at.query_params["thread"] == ["t-1"] or at.query_params["thread"] == "t-1"
