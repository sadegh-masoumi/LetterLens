"""A pending approval survives a restart: the state is in Postgres, not in memory."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from letterlens.agent.graph import build_graph, turn_input
from tests.agent_fakes import (
    REMINDER,
    ScriptedAgentLLM,
    decision,
    make_deps,
    store_with_reference_letter,
)

pytestmark = pytest.mark.db


async def new_process(database_url: str, deps: Any) -> tuple[Any, AsyncConnectionPool[Any]]:
    """What the API does at startup: a fresh pool, checkpointer and compiled graph."""
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        database_url,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    await pool.open()
    saver = AsyncPostgresSaver(pool)
    await saver.setup()
    return build_graph(deps, saver), pool


def test_resume_after_restart(database_url: str, tmp_path: Path) -> None:
    store, lid = store_with_reference_letter()
    deps = make_deps(tmp_path, ScriptedAgentLLM(decision(action=REMINDER)), store)
    config = {"configurable": {"thread_id": f"test-{uuid.uuid4()}"}}

    async def scenario() -> dict[str, Any]:
        graph1, pool1 = await new_process(database_url, deps)
        out = await graph1.ainvoke(turn_input("alice", "Bis wann?", str(lid)), config)
        assert out["__interrupt__"][0].value["action"]["reminder_date"] == "2026-12-10"
        await pool1.close()  # "API restart": process 1 is gone, nothing in memory

        graph2, pool2 = await new_process(database_url, deps)
        try:
            snap = await graph2.aget_state(config)
            assert snap.next == ("human_approval",)  # still waiting, read from Postgres
            return await graph2.ainvoke(Command(resume={"approved": True}), config)
        finally:
            await pool2.close()

    final = asyncio.run(scenario())
    assert final["action_result"]["status"] == "done"
    assert Path(final["action_result"]["file"]).is_file()
