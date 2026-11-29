"""POST /ask with a scripted LLM and a stub retriever (no DB, no models, no network)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from letterlens.api.deps import get_letter_store, get_llm_client, get_retriever
from letterlens.api.main import create_app
from letterlens.letters.models import Brief
from letterlens.letters.store import InMemoryLetterStore
from letterlens.retrieval.retriever import RetrievalResult, RetrievedChunk, StageScores
from tests.fakes import REFERENCE_BRIEF, ScriptedModel, make_client, override_security

CHUNK = RetrievedChunk(
    id=7,
    source="ao_schaetzung",
    page=None,
    section="§ 162 AO",
    content="§ 162 AO – Schätzung ... (1) Soweit die Finanzbehörde ...",
    scores=StageScores(),
)


class StubRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, list[str]]] = []

    async def retrieve(self, query: str, *, user_id: str | None, alt_queries: Any = ()) -> Any:
        self.calls.append((query, user_id, list(alt_queries)))
        return RetrievalResult(
            query=query, index="test", chunks=[CHUNK], queries=[query, *alt_queries]
        )


def setup(tmp_path: Path, *steps: Any) -> tuple[TestClient, StubRetriever, InMemoryLetterStore]:
    app = create_app()
    retriever, letters = StubRetriever(), InMemoryLetterStore()
    client = make_client(tmp_path, ScriptedModel(*steps))
    app.dependency_overrides[get_llm_client] = lambda: client
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_letter_store] = lambda: letters
    override_security(app)
    return TestClient(app), retriever, letters


REWRITE = {"language": "de", "queries": ["Folgen bei Nichtvorlage von Unterlagen, Schätzung"]}
DRAFT = {
    "answer": "Das Finanzamt kann schätzen [1].",
    "cited": [1],
    "answerable": True,
    "confidence": "high",
}


def test_ask_rewrites_retrieves_and_cites(tmp_path: Path) -> None:
    api, retriever, letters = setup(tmp_path, REWRITE, DRAFT)
    lid = letters.save(
        owner="alice", filename="b.pdf", text="...", brief=Brief.model_validate(REFERENCE_BRIEF)
    )
    r = api.post(
        "/ask",
        headers={"X-User-Id": "alice"},
        json={"question": "Was passiert, wenn ich nichts schicke?", "letter_id": str(lid)},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "Das Finanzamt kann schätzen [ao_schaetzung, § 162 AO]."
    assert body["citations"][0]["chunk_id"] == 7
    assert body["letter"]["absender"] == "Finanzamt Mainz"
    assert body["meta"]["queries"][1] == REWRITE["queries"][0]
    assert "keine Rechts- oder Steuerberatung" in body["disclaimer"]
    assert retriever.calls[0][1] == "alice"  # retrieval is scoped to the caller


def test_other_users_letter_is_404(tmp_path: Path) -> None:
    api, _, letters = setup(tmp_path, REWRITE, DRAFT)
    lid = letters.save(
        owner="alice", filename="b.pdf", text="...", brief=Brief.model_validate(REFERENCE_BRIEF)
    )
    r = api.post(
        "/ask",
        headers={"X-User-Id": "bob"},
        json={"question": "Was steht im Brief?", "letter_id": str(lid)},
    )
    assert r.status_code == 404


def test_rewrite_can_be_switched_off(tmp_path: Path) -> None:
    api, retriever, _ = setup(tmp_path, DRAFT)
    r = api.post(
        "/ask",
        headers={"X-User-Id": "alice"},
        json={"question": "Wie hoch ist der Säumniszuschlag?", "rewrite": False},
    )
    assert r.status_code == 200, r.text
    assert retriever.calls[0][2] == []
