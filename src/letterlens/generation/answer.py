"""Question -> (query rewrite) -> hybrid retrieval -> grounded answer with citations.

Citation design: the model never writes source names itself. It only cites
excerpt *numbers* ([1], [2]); the server maps each number to the real chunk
metadata and renders the label `[source, S. page, section]`. A model cannot
invent a source this way, and an out-of-range number is detected and dropped.

Only the *structured* letter facts (`Brief`) go into the prompts, never the
raw letter text: a hidden instruction inside a letter cannot reach the answer
model through this path (raw-text defences follow in Phase 5).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from letterlens.letters.models import Brief
from letterlens.llm.client import LLMClient
from letterlens.llm.usage import UsageRecord
from letterlens.prompts import load_prompt
from letterlens.retrieval.retriever import HybridRetriever, RetrievalResult, RetrievedChunk

REWRITE_PROMPT = ("rewrite_query", 1)
ANSWER_PROMPT = ("answer_question", 1)
_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


LANGUAGE_NAMES = {"de": "German", "en": "English", "fa": "Persian (Farsi)"}


class SearchQueries(BaseModel):
    language: Literal["de", "en", "fa", "other"] = Field(
        description="Language of the user's question (ISO code)."
    )
    queries: list[str] = Field(
        min_length=1,
        max_length=3,
        description="One formal German search query per information need.",
    )


class AnswerDraft(BaseModel):
    answer: str = Field(description="Answer with [n] markers after supported statements.")
    cited: list[int] = Field(description="Excerpt numbers used in the answer.")
    answerable: bool = Field(description="False if the excerpts do not cover the question.")
    confidence: Literal["high", "medium", "low"]


class Citation(BaseModel):
    n: int
    chunk_id: int
    source: str
    page: int | None
    section: str | None
    label: str


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    answerable: bool
    confidence: Literal["high", "medium", "low"]
    invalid_citations: list[int] = Field(
        default_factory=list, description="Numbers the model cited that do not exist."
    )


@dataclass
class AskResult:
    answer: Answer
    rewritten_queries: list[str]
    retrieval: RetrievalResult
    usage: list[UsageRecord] = field(default_factory=list)


def citation_label(chunk: RetrievedChunk) -> str:
    parts = [chunk.source]
    if chunk.page is not None:
        parts.append(f"S. {chunk.page}")
    if chunk.section:
        parts.append(chunk.section)
    return "[" + ", ".join(parts) + "]"


def facts_block(brief: Brief | None) -> str:
    if brief is None:
        return ""
    return f"<<<FACTS\n{json.dumps(brief.model_dump(mode='json'), ensure_ascii=False)}\nFACTS>>>\n"


def sources_block(chunks: list[RetrievedChunk]) -> str:
    body = "\n\n".join(
        f"[{i}] {citation_label(c)}\n{c.content}" for i, c in enumerate(chunks, start=1)
    )
    return f"<<<SOURCES\n{body}\nSOURCES>>>"


def resolve_citations(draft: AnswerDraft, chunks: list[RetrievedChunk]) -> Answer:
    """Replace [n] markers with real labels; collect valid citations; drop invalid numbers."""
    valid = {i: c for i, c in enumerate(chunks, start=1)}
    used: set[int] = set()
    invalid: set[int] = set()

    def replace(m: re.Match[str]) -> str:
        labels = []
        for num in (int(x) for x in m.group(1).split(",")):
            if num in valid:
                used.add(num)
                labels.append(citation_label(valid[num]))
            else:
                invalid.add(num)
        return " ".join(dict.fromkeys(labels))  # keep order, drop duplicates

    text = _MARKER.sub(replace, draft.answer)
    text = re.sub(r"\s+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()
    invalid |= {n for n in draft.cited if n not in valid}
    used |= {n for n in draft.cited if n in valid}
    citations = [
        Citation(n=n, chunk_id=valid[n].id, source=valid[n].source, page=valid[n].page,
                 section=valid[n].section, label=citation_label(valid[n]))
        for n in sorted(used)
    ]  # fmt: skip
    return Answer(
        answer=text,
        citations=citations,
        # An answer that claims to be answerable but cites nothing is not grounded.
        answerable=draft.answerable and bool(citations),
        confidence=draft.confidence if citations else "low",
        invalid_citations=sorted(invalid),
    )


async def rewrite_query(
    client: LLMClient, question: str, brief: Brief | None
) -> tuple[list[str], str, UsageRecord]:
    """Query rewriting / decomposition: colloquial, multilingual question -> 1-3 formal
    German queries, one per information need (e.g. deadline vs. consequences)."""
    prompt = load_prompt(*REWRITE_PROMPT)
    # Question first: the language is detected from it, not from the German facts.
    user_input = f"Question: {question}\n\n{facts_block(brief)}"
    r = await client.run_structured(prompt, user_input, SearchQueries, purpose="rewrite_query")
    queries = [q.strip() for q in r.output.queries if q.strip()][:3]
    return queries, r.output.language, r.usage


async def ask(
    question: str,
    *,
    user_id: str | None,
    client: LLMClient,
    retriever: HybridRetriever,
    brief: Brief | None = None,
    rewrite: bool = True,
) -> AskResult:
    usage: list[UsageRecord] = []
    rewritten: list[str] = []
    language = "other"
    if rewrite:
        rewritten, language, rec = await rewrite_query(client, question, brief)
        usage.append(rec)

    retrieval = await retriever.retrieve(question, user_id=user_id, alt_queries=rewritten)
    if not retrieval.chunks:
        empty = Answer(answer="Dazu enthalten die Quellen keine Angaben.", citations=[],
                       answerable=False, confidence="low")  # fmt: skip
        return AskResult(empty, rewritten, retrieval, usage)

    prompt = load_prompt(*ANSWER_PROMPT)
    answer_language = LANGUAGE_NAMES.get(language, "the language of the question")
    user_input = (
        f"Answer language: {answer_language}\n\nQuestion: {question}\n\n"
        f"{facts_block(brief)}{sources_block(retrieval.chunks)}\n\n"
        f"Reminder: write the entire answer in {answer_language}."
    )
    r = await client.run_structured(prompt, user_input, AnswerDraft, purpose="answer_question")
    usage.append(r.usage)
    return AskResult(resolve_citations(r.output, retrieval.chunks), rewritten, retrieval, usage)
