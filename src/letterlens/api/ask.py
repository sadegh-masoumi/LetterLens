"""`POST /ask` (question + optional letter) and `GET /chunks/{id}`."""

from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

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
from letterlens.generation.answer import ANSWER_PROMPT, REWRITE_PROMPT, Citation, ask
from letterlens.guardrails.output import guard_output
from letterlens.guardrails.pii import restore, restore_obj
from letterlens.guardrails.pipeline import BLOCKED_ANSWER, check_message
from letterlens.ingestion.store import ChunkStore
from letterlens.letters.models import Brief
from letterlens.letters.store import LetterStore
from letterlens.llm.client import LLMClient
from letterlens.observability.tracing import tracing
from letterlens.retrieval.retriever import HybridRetriever, StageScores
from letterlens.security.audit import AuditEvent, AuditLog, sha256
from letterlens.security.vault import PiiVault

router = APIRouter(tags=["ask"])

DISCLAIMER = "Allgemeine Information, keine Rechts- oder Steuerberatung."


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    letter_id: uuid.UUID | None = None
    rewrite: bool = Field(default=True, description="LLM query rewriting before retrieval")


class SourceChunk(BaseModel):
    chunk_id: int
    source: str
    page: int | None
    section: str | None
    content: str
    scores: StageScores


class AskMeta(BaseModel):
    index: str
    queries: list[str]
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    answerable: bool
    confidence: Literal["high", "medium", "low"]
    letter: Brief | None
    sources: list[SourceChunk]
    meta: AskMeta
    security_notices: list[str] = []
    disclaimer: str = DISCLAIMER


@router.post("/ask", response_model=AskResponse)
async def ask_endpoint(  # noqa: PLR0917 - FastAPI dependencies
    req: AskRequest,
    user_id: Annotated[str, Depends(get_user_id)],
    client: Annotated[LLMClient, Depends(get_llm_client)],
    retriever: Annotated[HybridRetriever, Depends(get_retriever)],
    letters: Annotated[LetterStore, Depends(get_letter_store)],
    chunks: Annotated[ChunkStore, Depends(get_chunk_store)],
    vault: Annotated[PiiVault, Depends(get_pii_vault)],
    audit: Annotated[AuditLog, Depends(get_audit_log)],
) -> AskResponse:
    s = get_settings()
    brief: Brief | None = None
    notices: list[str] = []
    if req.letter_id is not None:
        letter = letters.get(req.letter_id, owner=user_id)
        if letter is None:  # same answer for "does not exist" and "not yours"
            raise HTTPException(status.HTTP_404_NOT_FOUND, "letter not found")
        brief = letter.brief  # masked: tokens instead of personal data
        notices += letter.security_notices

    with tracing.observation("input_guardrails", as_type="guardrail") as span:
        msg = check_message(req.question, s, owner=user_id, vault=vault)
        span.update(output=msg.decisions())
    tracing.update_current(input={"question": msg.text, "letter_id": str(req.letter_id)})
    event = AuditEvent(
        event="ask",
        user_id=user_id,
        outcome="ok",
        input_sha256=sha256(req.question),
        prompt_versions=[f"{n}.v{v}" for n, v in (REWRITE_PROMPT, ANSWER_PROMPT)],
        guardrails={"input": msg.decisions()},
    )
    mapping = vault.mapping(user_id)
    shown_brief = (
        Brief.model_validate(restore_obj(brief.model_dump(mode="json"), mapping)) if brief else None
    )
    if msg.blocked:  # refused before any LLM call
        event.outcome = "blocked"
        audit.record(event)
        return AskResponse(
            answer=BLOCKED_ANSWER,
            citations=[],
            answerable=False,
            confidence="low",
            letter=shown_brief,
            sources=[],
            security_notices=[*notices, *msg.notices()],
            meta=AskMeta(
                index=s.default_index, queries=[], input_tokens=0, output_tokens=0, cost_usd=None
            ),
        )

    result = await ask(
        msg.text,
        user_id=user_id,
        client=client,
        retriever=retriever,
        brief=brief,
        rewrite=req.rewrite,
    )
    # Output guardrails: re-check chunk ownership in the DB, restore PII for the owner only.
    ids = [c.id for c in result.retrieval.chunks]
    visible = chunks.visible_owners(ids, user_id=user_id)
    answer_text, allowed, report = guard_output(
        result.answer.answer, mapping=mapping, chunk_ids=ids, visible=visible
    )
    citations = [c for c in result.answer.citations if c.chunk_id in allowed]
    notices += msg.notices() + report.notices()
    costs = [u.cost_usd for u in result.usage if u.cost_usd is not None]
    event.model_ids = sorted({u.model for u in result.usage})
    event.guardrails["output"] = {
        "dropped_foreign_chunks": report.dropped_foreign_chunks,
        "removed_foreign_tokens": report.removed_foreign_tokens,
        "ungrounded_sentences": len(report.ungrounded_sentences),
    }
    audit.record(event)
    tracing.update_current(
        output={
            "answer": result.answer.answer,  # masked version in the trace
            "citations": [c.label for c in citations],
            "answerable": result.answer.answerable,
        },
        metadata={"prompts": event.prompt_versions, "index": result.retrieval.index},
    )
    return AskResponse(
        answer=answer_text,
        citations=citations,
        answerable=result.answer.answerable,
        confidence=result.answer.confidence,
        letter=shown_brief,
        sources=[
            SourceChunk(
                chunk_id=c.id,
                source=c.source,
                page=c.page,
                section=c.section,
                content=restore(c.content, mapping) if visible[c.id] == user_id else c.content,
                scores=c.scores,
            )
            for c in result.retrieval.chunks
            if c.id in visible
        ],
        meta=AskMeta(
            index=result.retrieval.index,
            queries=result.retrieval.queries,
            input_tokens=sum(u.input_tokens for u in result.usage),
            output_tokens=sum(u.output_tokens for u in result.usage),
            cost_usd=sum(costs, Decimal(0)) if costs else None,
        ),
        security_notices=list(dict.fromkeys(notices)),
    )


class ChunkResponse(BaseModel):
    chunk_id: int
    index: str
    source: str
    owner: str
    page: int | None
    section: str | None
    chunk_no: int
    content: str


@router.get("/chunks/{chunk_id}", response_model=ChunkResponse)
def get_chunk(
    chunk_id: int,
    user_id: Annotated[str, Depends(get_user_id)],
    store: Annotated[ChunkStore, Depends(get_chunk_store)],
    vault: Annotated[PiiVault, Depends(get_pii_vault)],
) -> ChunkResponse:
    c = store.get_chunk(chunk_id, user_id=user_id)
    if c is None:  # missing and "belongs to someone else" look the same
        raise HTTPException(status.HTTP_404_NOT_FOUND, "chunk not found")
    return ChunkResponse(
        chunk_id=c.id,
        index=c.index_name,
        source=c.source,
        owner=c.owner,
        page=c.page,
        section=c.section,
        chunk_no=c.chunk_no,
        # The user's own documents are stored masked; show them the real values.
        content=restore(c.content, vault.mapping(user_id)) if c.owner == user_id else c.content,
    )
