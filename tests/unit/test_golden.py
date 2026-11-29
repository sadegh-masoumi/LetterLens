"""Sanity checks on the drafted golden dataset (structure, not legal correctness)."""

from __future__ import annotations

from letterlens.evaluation.golden import LETTERS_DIR, load_golden
from letterlens.ingestion.sources import StatuteSource, load_sources


def corpus_sections() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for s in load_sources():
        if isinstance(s, StatuteSource):
            out[s.id] = {f"§ {n} {s.abbr}" for n in s.sections}
    return out


def test_dataset_loads_and_has_expected_shape() -> None:
    items = load_golden()
    assert len(items) >= 50
    assert {i.lang for i in items} == {"de", "en", "fa"}
    assert sum(1 for i in items if not i.answerable) >= 3
    assert len(load_golden(subset="ci")) == 10


def test_every_expected_source_exists_in_the_corpus() -> None:
    sections = corpus_sections()
    for item in load_golden():
        for src in item.expected_sources:
            assert src.source in sections, f"{item.id}: unknown source {src.source}"
            assert src.section in sections[src.source], f"{item.id}: {src.section} not in corpus"


def test_letter_references_exist() -> None:
    for item in load_golden():
        if item.letter:
            assert (LETTERS_DIR / f"{item.letter}.json").is_file()


def test_reviewed_only_filter() -> None:
    assert all(i.reviewed for i in load_golden(reviewed_only=True))
