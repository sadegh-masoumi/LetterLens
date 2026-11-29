"""/chat and /threads endpoints with the agent graph on fakes (no DB, no LLM)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from letterlens.agent.graph import build_graph
from letterlens.api.chat import get_agent_graph
from letterlens.api.main import create_app
from tests.agent_fakes import (
    REMINDER,
    ScriptedAgentLLM,
    decision,
    make_deps,
    store_with_reference_letter,
)
from tests.fakes import override_security

ALICE, BOB = {"X-User-Id": "alice"}, {"X-User-Id": "bob"}


@pytest.fixture
def api(tmp_path: Path) -> tuple[TestClient, str]:
    store, lid = store_with_reference_letter()
    graph = build_graph(
        make_deps(tmp_path, ScriptedAgentLLM(decision(action=REMINDER)), store), InMemorySaver()
    )
    app = create_app()
    app.dependency_overrides[get_agent_graph] = lambda: graph
    override_security(app)
    return TestClient(app), str(lid)


def start(client: TestClient, lid: str) -> Any:
    r = client.post("/chat", headers=ALICE, json={"message": "Bis wann?", "letter_id": lid})
    assert r.status_code == 200, r.text
    return r.json()


def test_chat_pauses_then_approve_executes(api: tuple[TestClient, str]) -> None:
    client, lid = api
    body = start(client, lid)
    assert body["status"] == "awaiting_approval"
    assert body["pending_action"]["reminder_date"] == "2026-12-10"
    assert "[ao_schaetzung, § 162 AO]" in body["answer"]
    assert "keine Rechts- oder Steuerberatung" in body["disclaimer"]

    tid = body["thread_id"]
    assert client.get(f"/threads/{tid}", headers=ALICE).json()["status"] == "awaiting_approval"
    done = client.post(f"/threads/{tid}/approve", headers=ALICE).json()
    assert done["status"] == "answered"
    assert done["action_result"]["status"] == "done"
    assert Path(done["action_result"]["file"]).is_file()


def test_other_user_cannot_see_or_approve_thread(api: tuple[TestClient, str]) -> None:
    client, lid = api
    tid = start(client, lid)["thread_id"]
    assert client.get(f"/threads/{tid}", headers=BOB).status_code == 404
    assert client.post(f"/threads/{tid}/approve", headers=BOB).status_code == 404
    assert (
        client.post("/chat", headers=BOB, json={"message": "x", "thread_id": tid}).status_code
        == 404
    )


def test_conflicts(api: tuple[TestClient, str]) -> None:
    client, lid = api
    tid = start(client, lid)["thread_id"]
    # A new message while an approval is pending is refused...
    r = client.post("/chat", headers=ALICE, json={"message": "Noch was", "thread_id": tid})
    assert r.status_code == 409
    # ...and after deciding, there is nothing left to approve.
    assert client.post(f"/threads/{tid}/reject", headers=ALICE).json()["status"] == "answered"
    assert client.post(f"/threads/{tid}/approve", headers=ALICE).status_code == 409


def test_unknown_thread_is_404(api: tuple[TestClient, str]) -> None:
    client, _ = api
    assert client.get("/threads/does-not-exist", headers=ALICE).status_code == 404
