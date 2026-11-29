"""Fakes for agent tests: a scripted tool-calling LLM and an in-memory knowledge toolset."""

from __future__ import annotations

import uuid
from datetime import date
from pathlib import Path
from typing import Any

from pydantic_ai import FunctionToolset, ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from letterlens.agent.graph import AgentDeps
from letterlens.letters.models import Brief
from letterlens.letters.store import InMemoryLetterStore
from letterlens.llm.client import LLMClient
from letterlens.llm.usage import InMemoryUsageStore
from tests.fakes import REFERENCE_BRIEF, fake_settings

TODAY = date(2026, 11, 27)

PASSAGES = [
    {
        "chunk_id": 407,
        "source": "ao_schaetzung",
        "section": "§ 162 AO",
        "page": None,
        "score": 0.98,
        "content": "§ 162 AO – Schätzung von Besteuerungsgrundlagen ...",
    },
    {
        "chunk_id": 374,
        "source": "ao_fristen",
        "section": "§ 109 AO",
        "page": None,
        "score": 0.7,
        "content": "§ 109 AO – Verlängerung von Fristen ...",
    },
]


def decision(
    answer: str = "Bis zum 15.12.2026. Sonst Schätzung [#407].",
    action: dict[str, Any] | None = None,
    language: str = "de",
) -> dict[str, Any]:
    return {"answer": answer, "answerable": True, "language": language, "proposed_action": action}


REMINDER = {
    "type": "create_reminder",
    "reason": "Frist nicht verpassen",
    "reminder_title": "Frist Finanzamt",
}


class ScriptedAgentLLM:
    """1st model call: call `search_knowledge`; after a tool result: return `final`."""

    def __init__(self, final: dict[str, Any], *, search: bool = True) -> None:
        self.final = final
        self.search = search
        self.calls = 0
        self.tool_names_seen: list[str] = []
        self.seen: list[str] = []  # everything the "provider" received

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.calls += 1
        self.seen.append(repr(messages))
        self.tool_names_seen = [t.name for t in info.function_tools]
        has_tool_result = any(
            isinstance(p, ToolReturnPart) for m in messages for p in getattr(m, "parts", [])
        )
        if self.search and not has_tool_result:
            return ModelResponse(
                parts=[
                    ToolCallPart("search_knowledge", {"query": "Schätzung Besteuerungsgrundlagen"})
                ]
            )
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, self.final)])


def knowledge_toolset(seen_users: list[str], user: str) -> FunctionToolset[Any]:
    ts = FunctionToolset[Any]()

    @ts.tool_plain
    def search_knowledge(query: str, top_k: int = 4) -> dict[str, Any]:
        """Search the knowledge base."""
        seen_users.append(user)
        return {"query": query, "passages": PASSAGES[:top_k]}

    return ts


def make_deps(
    tmp_path: Path,
    llm: ScriptedAgentLLM,
    letters: InMemoryLetterStore | None = None,
    seen_users: list[str] | None = None,
) -> AgentDeps:
    s = fake_settings(tmp_path, outbox_dir=tmp_path / "outbox", reminder_days_before=5)
    client = LLMClient(s, InMemoryUsageStore(), model_factory=lambda: FunctionModel(llm))
    store = letters if letters is not None else InMemoryLetterStore()
    users = seen_users if seen_users is not None else []
    return AgentDeps(
        llm=client,
        letters=store,
        toolset_for=lambda user: knowledge_toolset(users, user),
        settings=s,
        today=lambda: TODAY,
    )


def store_with_reference_letter(owner: str = "alice") -> tuple[InMemoryLetterStore, uuid.UUID]:
    store = InMemoryLetterStore()
    lid = store.save(
        owner=owner,
        filename="finanzamt.pdf",
        text="...",
        brief=Brief.model_validate(REFERENCE_BRIEF),
    )
    return store, lid
