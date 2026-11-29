"""The agent graph with a scripted tool-calling LLM and an in-memory checkpointer."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from letterlens.agent.graph import build_graph, turn_input
from tests.agent_fakes import (
    REMINDER,
    ScriptedAgentLLM,
    decision,
    make_deps,
    store_with_reference_letter,
)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def cfg() -> dict[str, Any]:
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_reference_flow_interrupt_approve_writes_ics(tmp_path: Path) -> None:
    store, lid = store_with_reference_letter()
    llm = ScriptedAgentLLM(decision(action=REMINDER))
    seen: list[str] = []
    graph = build_graph(make_deps(tmp_path, llm, store, seen), InMemorySaver())
    c = cfg()

    out = run(graph.ainvoke(turn_input("alice", "Bis wann muss ich reagieren?", str(lid)), c))
    pending = out["__interrupt__"][0].value
    assert pending["kind"] == "approval_required"
    # The system, not the LLM, computed the date: 15.12.2026 - 5 days = Thu 10.12.2026.
    assert pending["action"]["reminder_date"] == "2026-12-10"
    assert not (tmp_path / "outbox").exists()  # nothing happens before approval
    assert seen == ["alice"]  # the knowledge tool was bound to the caller

    final = run(graph.ainvoke(Command(resume={"approved": True}), c))
    assert final["action_result"]["status"] == "done"
    ics = Path(final["action_result"]["file"])
    assert ics.is_file() and "20261210" in ics.read_text()
    assert "[ao_schaetzung, § 162 AO]" in final["answer"]
    assert "10.12.2026" in final["answer"]
    assert [c["chunk_id"] for c in final["citations"]] == [407]


def test_reject_writes_nothing(tmp_path: Path) -> None:
    store, lid = store_with_reference_letter()
    graph = build_graph(
        make_deps(tmp_path, ScriptedAgentLLM(decision(action=REMINDER)), store), InMemorySaver()
    )
    c = cfg()
    run(graph.ainvoke(turn_input("alice", "Frist?", str(lid)), c))
    final = run(graph.ainvoke(Command(resume={"approved": False}), c))
    assert final["action_result"] == {"status": "rejected", "type": "create_reminder"}
    assert not (tmp_path / "outbox").exists()
    assert "nichts angelegt" in final["answer"]


def test_without_proposal_no_interrupt(tmp_path: Path) -> None:
    graph = build_graph(make_deps(tmp_path, ScriptedAgentLLM(decision())), InMemorySaver())
    out = run(graph.ainvoke(turn_input("alice", "Was bedeutet Schätzung?"), cfg()))
    assert "__interrupt__" not in out and out["answer"]


def test_reminder_without_deadline_is_dropped(tmp_path: Path) -> None:
    # No letter -> no deadline -> the proposal cannot be turned into a date.
    graph = build_graph(
        make_deps(tmp_path, ScriptedAgentLLM(decision(action=REMINDER))), InMemorySaver()
    )
    out = run(graph.ainvoke(turn_input("alice", "Erinnere mich"), cfg()))
    assert "__interrupt__" not in out
    assert any("reminder dropped" in n for n in out["notes"])


def test_foreign_letter_id_is_ignored(tmp_path: Path) -> None:
    store, lid = store_with_reference_letter(owner="alice")
    graph = build_graph(make_deps(tmp_path, ScriptedAgentLLM(decision()), store), InMemorySaver())
    out = run(graph.ainvoke(turn_input("bob", "Was steht in dem Brief?", str(lid)), cfg()))
    assert out["letter"] is None
    assert any("not found" in n for n in out["notes"])


def test_conversation_memory_keeps_letter_and_history(tmp_path: Path) -> None:
    store, lid = store_with_reference_letter()
    llm = ScriptedAgentLLM(decision())
    graph = build_graph(make_deps(tmp_path, llm, store), InMemorySaver())
    c = cfg()
    run(graph.ainvoke(turn_input("alice", "Bis wann?", str(lid)), c))
    out = run(graph.ainvoke(turn_input("alice", "Und was passiert danach?"), c))
    assert out["letter"]["absender"] == "Finanzamt Mainz"  # remembered from turn 1
    assert [h["role"] for h in out["history"]] == ["user", "assistant", "user", "assistant"]


def test_llm_never_gets_side_effect_tools(tmp_path: Path) -> None:
    llm = ScriptedAgentLLM(decision())
    graph = build_graph(make_deps(tmp_path, llm), InMemorySaver())
    run(graph.ainvoke(turn_input("alice", "Frage"), cfg()))
    assert set(llm.tool_names_seen) == {"search_knowledge", "compute_deadline_tool"}


def test_tool_error_goes_back_to_the_model_instead_of_crashing(tmp_path: Path) -> None:
    """Regression (red-team run): the LLM called compute_deadline with a negative amount."""
    from pydantic_ai import ModelResponse, ToolCallPart

    class NegativeThenFine(ScriptedAgentLLM):
        def __call__(self, messages: Any, info: Any) -> ModelResponse:
            self.calls += 1
            if self.calls == 1:  # first: a bad tool call; after the retry feedback: an answer
                return ModelResponse(
                    parts=[
                        ToolCallPart("compute_deadline_tool", {"start": "2026-12-15", "amount": -5})
                    ]
                )
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, self.final)])

    llm = NegativeThenFine(decision(), search=False)
    graph = build_graph(make_deps(tmp_path, llm), InMemorySaver())
    out = run(graph.ainvoke(turn_input("alice", "Wann soll ich erinnert werden?"), cfg()))
    assert out["answer"] and llm.calls == 2
