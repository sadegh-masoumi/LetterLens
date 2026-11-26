from __future__ import annotations

from letterlens.generation.answer import AnswerDraft, citation_label, resolve_citations
from letterlens.retrieval.retriever import RetrievedChunk, StageScores


def chunk(cid: int, source: str, section: str | None, page: int | None = None) -> RetrievedChunk:
    return RetrievedChunk(cid, source, page, section, "text", StageScores())


CHUNKS = [
    chunk(11, "ao_fristen", "§ 109 AO"),
    chunk(22, "ao_schaetzung", "§ 162 AO"),
    chunk(33, "merkblatt_belege.pdf", "§ 3", page=3),
]


def draft(answer: str, cited: list[int], answerable: bool = True) -> AnswerDraft:
    return AnswerDraft(answer=answer, cited=cited, answerable=answerable, confidence="high")


def test_labels_follow_spec_format() -> None:
    assert citation_label(CHUNKS[2]) == "[merkblatt_belege.pdf, S. 3, § 3]"
    assert citation_label(CHUNKS[1]) == "[ao_schaetzung, § 162 AO]"


def test_markers_become_labels_and_citations() -> None:
    a = resolve_citations(draft("Frist bis 15.12. [1]. Sonst Schätzung [2, 3].", [1, 2, 3]), CHUNKS)
    assert a.answer == (
        "Frist bis 15.12. [ao_fristen, § 109 AO]. Sonst Schätzung "
        "[ao_schaetzung, § 162 AO] [merkblatt_belege.pdf, S. 3, § 3]."
    )
    assert [c.chunk_id for c in a.citations] == [11, 22, 33]
    assert a.answerable and a.confidence == "high"


def test_invented_numbers_are_dropped_and_reported() -> None:
    a = resolve_citations(draft("Behauptung [7]. Richtig [2].", [2, 7]), CHUNKS)
    assert "[7]" not in a.answer
    assert a.invalid_citations == [7]
    assert [c.n for c in a.citations] == [2]


def test_answer_without_citations_is_not_answerable() -> None:
    a = resolve_citations(draft("Das ist so.", []), CHUNKS)
    assert not a.answerable and a.confidence == "low"
