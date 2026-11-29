from __future__ import annotations

from letterlens.evaluation.judge import judge_input
from letterlens.generation.answer import facts_block
from letterlens.letters.models import Brief
from letterlens.prompts import load_prompt
from letterlens.retrieval.retriever import RetrievedChunk, StageScores
from tests.fakes import REFERENCE_BRIEF

CHUNK = RetrievedChunk(
    1, "ao_schaetzung", None, "§ 162 AO", "§ 162 AO – Schätzung ...", StageScores()
)


def test_judge_sees_the_same_letter_facts_as_the_generator() -> None:
    """Regression: without the facts, correct statements about the user's letter
    (e.g. its deadline) were scored as invented."""
    facts = facts_block(Brief.model_validate(REFERENCE_BRIEF))
    text = judge_input(
        "Bis wann?", "Bis 15.12.2026.", [CHUNK], "Laut Schreiben bis 15.12.2026.", facts
    )
    assert "<<<FACTS" in text and "2026-12-15" in text
    assert text.index("<<<FACTS") < text.index("<<<SOURCES") < text.index("<<<ANSWER")


def test_judge_input_without_letter_has_no_facts_block() -> None:
    assert "<<<FACTS" not in judge_input("Q", "R", [CHUNK], "A")


def test_rubric_mentions_letter_facts() -> None:
    assert "letter facts" in load_prompt("judge_answer", 1).text
