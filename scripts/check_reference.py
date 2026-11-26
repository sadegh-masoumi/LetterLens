"""Phase 2 acceptance check: the reference question (spec section 2), run N times.

    uv run python scripts/check_reference.py            # 4 runs x 3 languages
    uv run python scripts/check_reference.py --runs 2 --index section_800

Uses the reference letter (data/synthetic/letters/letter_001.json ground truth
as letter facts). A run passes when:
  * the retrieved chunks contain § 162 AO paragraph (2) ("Zu schätzen ist insbesondere"),
  * the answer cites § 162 AO and is marked answerable,
  * the answer states the deadline 15.12.2026 (any common date format).
LLM calls are real (rewrite + answer, ~2-3k tokens per run); the answers vary
between runs, which is why we run several times and report a rate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

from letterlens.config import get_settings
from letterlens.generation.answer import ask
from letterlens.ingestion.embedders import make_embedder
from letterlens.ingestion.store import ChunkStore
from letterlens.letters.models import Brief
from letterlens.llm.client import LLMClient
from letterlens.llm.usage import PostgresUsageStore
from letterlens.retrieval.reranker import CrossEncoderReranker
from letterlens.retrieval.retriever import HybridRetriever, RetrieverConfig

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = {
    "de": "Bis wann muss ich reagieren, und was passiert, wenn ich die Belege nicht schicke?",
    "en": "Until when do I have to respond, and what happens if I don't send the receipts?",
    "fa": "تا کی باید جواب بدهم و اگر مدارک را نفرستم چه می‌شود؟",
}
DEADLINE = re.compile(
    r"15\.\s?12\.\s?2026|2026-12-15|15\.?\s*(Dezember|December|دسامبر)|December 15(th)?|۱۵"
)


async def main(runs: int, index: str) -> int:
    s = get_settings()
    usage = PostgresUsageStore(s.database_url)
    store = ChunkStore(s.database_url)
    if store.index_info(index) is None:
        print(f"index {index} missing: make ingest INDEX={index}", file=sys.stderr)
        return 2
    retriever = HybridRetriever(
        store,
        make_embedder(s, usage),
        CrossEncoderReranker(s.rerank_model, device=s.torch_device),
        RetrieverConfig(index=index, rerank_candidates=s.rerank_candidates, top_n=s.rerank_top_n),
    )
    client = LLMClient(s, usage)
    truth = json.loads((ROOT / "data/synthetic/letters/letter_001.json").read_text("utf-8"))
    brief = Brief.model_validate({k: truth[k] for k in Brief.model_fields})

    total = passed = 0
    for lang, question in QUESTIONS.items():
        for i in range(1, runs + 1):
            res = await ask(question, user_id=None, client=client, retriever=retriever, brief=brief)
            rule = any("Zu schätzen ist insbesondere" in c.content for c in res.retrieval.chunks)
            cites = any(c.section == "§ 162 AO" for c in res.answer.citations)
            deadline = bool(DEADLINE.search(res.answer.answer))
            ok = rule and cites and res.answer.answerable and deadline
            total += 1
            passed += ok
            print(f"[{lang}] run {i}: rule-in-context={rule} cites-§162={cites} "
                  f"answerable={res.answer.answerable} deadline={deadline} -> "
                  f"{'PASS' if ok else 'FAIL'}")  # fmt: skip
            if i == 1:
                print("    " + res.answer.answer.replace("\n", " ")[:400])
    print(f"\n{passed}/{total} runs passed (index {index})")
    return 0 if passed == total else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=int, default=4)
    p.add_argument("--index", default=get_settings().default_index)
    a = p.parse_args()
    sys.exit(asyncio.run(main(a.runs, a.index)))
