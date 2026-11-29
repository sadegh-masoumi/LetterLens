"""Agent endpoints: `POST /chat`, `GET /threads/{id}`, `POST /threads/{id}/approve|reject`.

A thread is one conversation with the LangGraph agent. Its state lives in the
Postgres checkpointer, so a pending approval survives an API restart: the
client simply calls approve/reject later with the same thread id.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from langgraph.types import Command
from pydantic import BaseModel, Field

from letterlens.agent.graph import AgentDeps, build_graph, render_answer, turn_input
from letterlens.api.deps import (
    get_audit_log,
    get_chunk_store,
    get_letter_store,
    get_llm_client,
    get_pii_vault,
    get_retriever,
    get_user_id,
)
from letterlens.config import get_settings
from letterlens.guardrails.output import scrub_action_claims
from letterlens.guardrails.pii import restore, restore_obj
from letterlens.ingestion.store import ChunkStore
from letterlens.mcp_server.server import KnowledgeServices, build_server
from letterlens.observability.tracing import tracing
from letterlens.security.audit import AuditEvent, AuditLog, sha256
from letterlens.security.vault import PiiVault

router = APIRouter(tags=["agent"])
DISCLAIMER = "Allgemeine Information, keine Rechts- oder Steuerberatung."
_graph_lock = asyncio.Lock()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = Field(default=None, description="omit to start a new conversation")
    letter_id: uuid.UUID | None = None


class ApprovalRequest(BaseModel):
    comment: str | None = Field(default=None, max_length=500)


class ChatResponse(BaseModel):
    thread_id: str
    status: Literal["answered", "awaiting_approval"]
    answer: str
    citations: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    pending_action: dict[str, Any] | None
    action_result: dict[str, Any] | None
    letter: dict[str, Any] | None
    security_notices: list[str] = []
    disclaimer: str = DISCLAIMER


async def get_agent_graph(request: Request) -> Any:
    """The compiled graph with a Postgres checkpointer, created on first use."""
    graph = getattr(request.app.state, "agent_graph", None)
    if graph is not None:
        return graph
    async with _graph_lock:
        if getattr(request.app.state, "agent_graph", None) is None:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver  # noqa: PLC0415
            from psycopg.rows import dict_row  # noqa: PLC0415
            from psycopg_pool import AsyncConnectionPool  # noqa: PLC0415
            from pydantic_ai.mcp import MCPToolset  # noqa: PLC0415

            s = get_settings()
            # Settings required by the checkpointer (same as its from_conn_string()).
            pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
                s.database_url,
                open=False,
                max_size=5,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            )
            await pool.open()
            saver = AsyncPostgresSaver(pool)
            await saver.setup()  # creates the checkpoint tables once (idempotent)

            if s.mcp_url:  # separate MCP server: identity travels as a header

                def toolset_for(user: str) -> Any:
                    return MCPToolset(s.mcp_url, headers={"X-User-Id": user})  # type: ignore[arg-type]
            else:  # in-process MCP server bound to this user, sharing the loaded models
                services = KnowledgeServices(get_retriever(request), get_chunk_store(request))

                def toolset_for(user: str) -> Any:
                    return MCPToolset(build_server(services, fixed_user=user))

            store = get_chunk_store(request)
            deps = AgentDeps(
                llm=get_llm_client(request),
                letters=get_letter_store(request),
                toolset_for=toolset_for,
                settings=s,
                vault=get_pii_vault(request),
                audit=get_audit_log(request),
                visible_owners=lambda ids, user: store.visible_owners(ids, user_id=user),
            )
            request.app.state.agent_pool = pool
            request.app.state.agent_graph = build_graph(deps, saver)
    return request.app.state.agent_graph


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


async def _owned_state(graph: Any, thread_id: str, user_id: str) -> Any:
    snap = await graph.aget_state(_config(thread_id))
    if not snap.values or snap.values.get("user_id") != user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "thread not found")
    return snap


class Presenter:
    """Turns (masked) graph state into a response for its owner: the API boundary is
    the only place where real personal values are put back."""

    def __init__(self, user_id: str, vault: PiiVault, chunks: ChunkStore) -> None:
        self.user_id, self.vault, self.chunks = user_id, vault, chunks

    def __call__(self, thread_id: str, values: dict[str, Any], pending: bool) -> ChatResponse:
        notices = list(values.get("security_notices", []))
        if pending:
            answer, citations, _ = render_answer(
                values.get("draft") or {}, values.get("retrieved", [])
            )
            answer, scrubbed = scrub_action_claims(answer)  # nothing has happened yet
            if scrubbed:
                notices.append("Eine Aussage über eine bereits ausgeführte Aktion wurde entfernt.")
        else:
            answer, citations = values.get("answer") or "", values.get("citations", [])
        mapping = self.vault.mapping(self.user_id)
        retrieved = values.get("retrieved", [])
        owners = self.chunks.visible_owners(
            [int(p["chunk_id"]) for p in retrieved], user_id=self.user_id
        )
        sources = [
            {**p, "content": restore(str(p.get("content", "")), mapping)}
            if owners.get(int(p["chunk_id"])) == self.user_id
            else p
            for p in retrieved
            if int(p["chunk_id"]) in owners
        ]
        return ChatResponse(
            thread_id=thread_id,
            status="awaiting_approval" if pending else "answered",
            answer=restore(answer, mapping),
            citations=citations,
            sources=sources,
            pending_action=restore_obj(values.get("pending_action"), mapping) if pending else None,
            action_result=None if pending else values.get("action_result"),
            letter=restore_obj(values.get("letter"), mapping),
            security_notices=list(dict.fromkeys(notices)),
        )


def get_presenter(
    user_id: Annotated[str, Depends(get_user_id)],
    vault: Annotated[PiiVault, Depends(get_pii_vault)],
    chunks: Annotated[ChunkStore, Depends(get_chunk_store)],
) -> Presenter:
    return Presenter(user_id, vault, chunks)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    user_id: Annotated[str, Depends(get_user_id)],
    graph: Annotated[Any, Depends(get_agent_graph)],
    present: Annotated[Presenter, Depends(get_presenter)],
    audit: Annotated[AuditLog, Depends(get_audit_log)],
) -> ChatResponse:
    thread_id = req.thread_id or str(uuid.uuid4())
    if req.thread_id:
        snap = await _owned_state(graph, thread_id, user_id)
        if snap.next:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                "an action is waiting for approval: approve or reject it first",
            )
    tracing.update_current(input={"thread_id": thread_id, "chars": len(req.message)})
    with tracing.session(thread_id):
        out = await graph.ainvoke(
            turn_input(user_id, req.message, str(req.letter_id) if req.letter_id else None),
            _config(thread_id),
        )
    pending = bool(out.get("__interrupt__"))
    resp = present(thread_id, out, pending)
    s = get_settings()
    audit.record(
        AuditEvent(
            event="chat",
            user_id=user_id,
            outcome="blocked" if out.get("blocked") else resp.status,
            model_ids=[] if out.get("blocked") else [s.llm_model_dev or s.ollama_model],
            prompt_versions=[] if out.get("blocked") else ["agent.v1"],
            input_sha256=sha256(req.message),
            guardrails=out.get("guardrails", {}),
            tools_called=out.get("tools_called", []),
        )
    )
    # Masked state in the trace, not the restored response.
    tracing.update_current(
        output={"status": resp.status, "answer": out.get("answer"), "blocked": out.get("blocked")}
    )
    return resp


@router.get("/threads/{thread_id}", response_model=ChatResponse)
async def get_thread(
    thread_id: str,
    user_id: Annotated[str, Depends(get_user_id)],
    graph: Annotated[Any, Depends(get_agent_graph)],
    present: Annotated[Presenter, Depends(get_presenter)],
) -> ChatResponse:
    snap = await _owned_state(graph, thread_id, user_id)
    return present(thread_id, snap.values, pending=bool(snap.next))


async def _decide(  # noqa: PLR0917
    graph: Any,
    thread_id: str,
    user_id: str,
    approved: bool,
    comment: str | None,
    present: Presenter,
    audit: AuditLog,
) -> ChatResponse:
    snap = await _owned_state(graph, thread_id, user_id)
    if not snap.next:
        raise HTTPException(status.HTTP_409_CONFLICT, "nothing is waiting for approval")
    # The human's decision as its own observation: approvals are auditable in the trace.
    with tracing.observation(
        "human_decision",
        as_type="guardrail",
        input={
            "approved": approved,
            "comment": comment,
            "action": snap.values.get("pending_action"),
        },
    ):
        pass
    with tracing.session(thread_id):
        out = await graph.ainvoke(
            Command(resume={"approved": approved, "comment": comment}), _config(thread_id)
        )
    resp = present(thread_id, out, pending=bool(out.get("__interrupt__")))
    audit.record(
        AuditEvent(
            event="approval",
            user_id=user_id,
            outcome=str((resp.action_result or {}).get("status")),
            approval={
                "approved": approved,
                "has_comment": bool(comment),
                "action": (snap.values.get("pending_action") or {}).get("type"),
                "thread_id": thread_id,
            },
        )
    )
    tracing.update_current(output={"approved": approved, "action_result": resp.action_result})
    return resp


@router.post("/threads/{thread_id}/approve", response_model=ChatResponse)
async def approve(  # noqa: PLR0917 - FastAPI dependencies
    thread_id: str,
    user_id: Annotated[str, Depends(get_user_id)],
    graph: Annotated[Any, Depends(get_agent_graph)],
    present: Annotated[Presenter, Depends(get_presenter)],
    audit: Annotated[AuditLog, Depends(get_audit_log)],
    body: ApprovalRequest | None = None,
) -> ChatResponse:
    comment = body.comment if body else None
    return await _decide(graph, thread_id, user_id, True, comment, present, audit)


@router.post("/threads/{thread_id}/reject", response_model=ChatResponse)
async def reject(  # noqa: PLR0917 - FastAPI dependencies
    thread_id: str,
    user_id: Annotated[str, Depends(get_user_id)],
    graph: Annotated[Any, Depends(get_agent_graph)],
    present: Annotated[Presenter, Depends(get_presenter)],
    audit: Annotated[AuditLog, Depends(get_audit_log)],
    body: ApprovalRequest | None = None,
) -> ChatResponse:
    comment = body.comment if body else None
    return await _decide(graph, thread_id, user_id, False, comment, present, audit)
