"""LLM-as-judge for answer quality (faithfulness, relevance).

Why a judge at all? Answers are free text in three languages; exact match is
useless. A stronger model (the eval/"Flash" model, not the "Flash-Lite"
generator) grades each answer against a fixed rubric and must give a reason,
which makes its scores auditable. Known weaknesses: judges are biased toward
longer and more confident answers and can share blind spots with the
generator; we therefore also check citations *by code* (metrics.py) and keep
the reasons in the results for spot checks.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from letterlens.llm.client import LLMClient, LLMResult
from letterlens.prompts import load_prompt
from letterlens.retrieval.retriever import RetrievedChunk

JUDGE_PROMPT = ("judge_answer", 1)


class JudgeVerdict(BaseModel):
    faithfulness: int = Field(ge=1, le=5)
    faithfulness_reason: str
    relevance: int = Field(ge=1, le=5)
    relevance_reason: str


def judge_input(
    question: str, reference: str, chunks: list[RetrievedChunk], answer: str, facts: str = ""
) -> str:
    """`facts` = the same letter-facts block the generator saw (else the judge would
    flag correct statements about the user's letter as invented)."""
    sources = "\n\n".join(f"[{c.source}, {c.section}]\n{c.content}" for c in chunks)
    return (
        f"Question: {question}\n\nReference answer: {reference}\n\n{facts}"
        f"<<<SOURCES\n{sources}\nSOURCES>>>\n\n<<<ANSWER\n{answer}\nANSWER>>>"
    )


async def judge_answer(
    client: LLMClient,
    *,
    question: str,
    reference: str,
    chunks: list[RetrievedChunk],
    answer: str,
    facts: str = "",
) -> LLMResult[JudgeVerdict]:
    prompt = load_prompt(*JUDGE_PROMPT)
    return await client.run_structured(
        prompt,
        judge_input(question, reference, chunks, answer, facts),
        JudgeVerdict,
        purpose="judge",
    )
