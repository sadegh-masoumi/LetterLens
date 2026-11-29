"""`POST /ask` (question + optional letter) and `GET /chunks/{id}`."""

from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from letterlens.api.deps import (
    get_chunk_store,
    get_letter_store,
    get_llm_client,
    get_retriever,
    get_user_id,
)
from letterlens.generation.answer import Citation, ask
from letterlens.ingestion.store import ChunkStore
from letterlens.letters.models import Brief
from letterlens.letters.store import LetterStore
from letterlens.llm.client import LLMClient
from letterlens.observability.tracing import tracing
from letterlens.retrieval.retriever import HybridRetriever, StageScores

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
    disclaimer: str = DISCLAIMER


@router.post("/ask", response_model=AskResponse)
async def ask_endpoint(
    req: AskRequest,
    user_id: Annotated[str, Depends(get_user_id)],
    client: Annotated[LLMClient, Depends(get_llm_client)],
    retriever: Annotated[HybridRetriever, Depends(get_retriever)],
    letters: Annotated[LetterStore, Depends(get_letter_store)],
) -> AskResponse:
    tracing.update_current(input={"question": req.question, "letter_id": str(req.letter_id)})
    brief: Brief | None = None
    if req.letter_id is not None:
        letter = letters.get(req.letter_id, owner=user_id)
        if letter is None:  # same answer for "does not exist" and "not yours"
            raise HTTPException(status.HTTP_404_NOT_FOUND, "letter not found")
        brief = letter.brief

    result = await ask(
        req.question,
        user_id=user_id,
        client=client,
        retriever=retriever,
        brief=brief,
        rewrite=req.rewrite,
    )
    costs = [u.cost_usd for u in result.usage if u.cost_usd is not None]
    tracing.update_current(
        output={
            "answer": result.answer.answer,
            "citations": [c.label for c in result.answer.citations],
            "answerable": result.answer.answerable,
        },
        metadata={
            "prompts": ["rewrite_query.v1", "answer_question.v1"],
            "index": result.retrieval.index,
        },
    )
    return AskResponse(
        answer=result.answer.answer,
        citations=result.answer.citations,
        answerable=result.answer.answerable,
        confidence=result.answer.confidence,
        letter=brief,
        sources=[
            SourceChunk(
                chunk_id=c.id,
                source=c.source,
                page=c.page,
                section=c.section,
                content=c.content,
                scores=c.scores,
            )
            for c in result.retrieval.chunks
        ],
        meta=AskMeta(
            index=result.retrieval.index,
            queries=result.retrieval.queries,
            input_tokens=sum(u.input_tokens for u in result.usage),
            output_tokens=sum(u.output_tokens for u in result.usage),
            cost_usd=sum(costs, Decimal(0)) if costs else None,
        ),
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
        content=c.content,
    )
