"""MCP knowledge server: tools over the real MCP protocol (in-memory transport)."""

from __future__ import annotations

import asyncio
from typing import Any

from mcp import Client

from letterlens.ingestion.store import StoredChunk
from letterlens.mcp_server.server import KnowledgeServices, build_server, identity_from
from letterlens.retrieval.retriever import RetrievalResult, RetrievedChunk, StageScores


class StubRetriever:
    def __init__(self) -> None:
        self.users: list[str | None] = []

    async def retrieve(self, query: str, *, user_id: str | None, alt_queries: Any = ()) -> Any:
        self.users.append(user_id)
        chunk = RetrievedChunk(
            7,
            "ao_schaetzung",
            None,
            "§ 162 AO",
            "§ 162 AO – Schätzung",
            StageScores(rerank_score=0.9),
        )
        return RetrievalResult(query=query, index="t", chunks=[chunk] * 3)


class StubStore:
    """Chunk 1 is public, chunk 2 belongs to alice (mirrors the SQL owner filter)."""

    def get_chunk(self, chunk_id: int, *, user_id: str) -> StoredChunk | None:
        owner = {1: "public", 2: "alice"}.get(chunk_id)
        if owner is None or owner not in ("public", user_id):
            return None
        return StoredChunk(chunk_id, "t", "src", owner, None, "§ 1", 0, f"chunk {chunk_id}")


def services() -> tuple[KnowledgeServices, StubRetriever]:
    r = StubRetriever()
    return KnowledgeServices(retriever=r, store=StubStore()), r  # type: ignore[arg-type]


async def call(server: Any, tool: str, args: dict[str, Any]) -> Any:
    async with Client(server) as c:
        return await c.call_tool(tool, args)


def test_tools_are_listed_without_identity_parameter() -> None:
    async def scenario() -> Any:
        async with Client(build_server(services()[0])) as c:
            return (await c.list_tools()).tools

    tools = {t.name: t for t in asyncio.run(scenario())}
    assert set(tools) == {"search_knowledge", "get_document_section"}
    for t in tools.values():  # the LLM cannot pass a user id
        assert not {"user", "user_id", "owner", "ctx"} & set(t.input_schema["properties"])


def test_search_uses_the_bound_identity_and_limits_top_k() -> None:
    svc, retriever = services()
    r = asyncio.run(
        call(
            build_server(svc, fixed_user="alice"),
            "search_knowledge",
            {"query": "Schätzung", "top_k": 2},
        )
    )
    assert retriever.users == ["alice"]
    assert [p["section"] for p in r.structured_content["passages"]] == ["§ 162 AO"] * 2


def test_get_section_enforces_owner() -> None:
    svc, _ = services()
    alice, bob = build_server(svc, fixed_user="alice"), build_server(svc, fixed_user="bob")
    assert asyncio.run(call(alice, "get_document_section", {"chunk_id": 2})).is_error is False
    assert asyncio.run(call(bob, "get_document_section", {"chunk_id": 2})).is_error is True
    assert asyncio.run(call(bob, "get_document_section", {"chunk_id": 1})).is_error is False
    anonymous = build_server(svc)
    assert asyncio.run(call(anonymous, "get_document_section", {"chunk_id": 2})).is_error is True


class _Ctx:
    def __init__(self, headers: dict[str, str] | None) -> None:
        self.headers = headers


def test_identity_from_http_header() -> None:
    assert identity_from(_Ctx({"X-User-Id": "alice"}), None) == "alice"  # type: ignore[arg-type]
    assert identity_from(_Ctx({"x-user-id": "public"}), None) is None  # type: ignore[arg-type]
    assert identity_from(_Ctx({"x-user-id": "Robert'); DROP"}), None) is None  # type: ignore[arg-type]
    assert identity_from(_Ctx(None), None) is None  # type: ignore[arg-type]  # stdio, no headers
    assert identity_from(_Ctx({"x-user-id": "mallory"}), "alice") == "alice"  # type: ignore[arg-type]
