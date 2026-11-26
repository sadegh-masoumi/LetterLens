from __future__ import annotations

import pytest

from letterlens.ingestion.chunkers import (
    FixedChunker,
    RecursiveChunker,
    SectionChunker,
    chunker_from_name,
    merge_pieces,
    split_sentences,
)
from letterlens.ingestion.documents import Document, Segment

# "Normal text": paragraphs of ordinary sentences, typical legal abbreviations included.
SENTENCES = [
    "Die Finanzbehörde ermittelt den Sachverhalt von Amts wegen.",
    "Die Beteiligten sind zur Mitwirkung bei der Ermittlung verpflichtet.",
    "Sie kommen der Mitwirkungspflicht insbesondere dadurch nach, dass sie Tatsachen offenlegen.",
    "Der Umfang richtet sich nach den Umständen des Einzelfalls gem. § 90 Abs. 1 S. 3 AO.",
    "Fristen können auf Antrag verlängert werden, z. B. bis zum 15.12. 2026 oder später.",
    "Werden Unterlagen nicht vorgelegt, kann die Behörde die Grundlagen schätzen.",
]


def doc_with(sections: dict[str, list[str]]) -> Document:
    segs = []
    for label, paras in sections.items():
        heading = f"{label} – Überschrift"
        segs.append(Segment(f"{heading}\n\n" + "\n\n".join(paras), section=label, heading=heading))
    return Document(source="test_doc", title="Test", owner="public", segments=segs)


NORMAL = doc_with(
    {
        "§ 1 AO": [" ".join(SENTENCES[:3]), " ".join(SENTENCES[3:])],
        "§ 2 AO": [" ".join(SENTENCES), " ".join(reversed(SENTENCES))],
        "§ 3 AO": [SENTENCES[0]],
    }
)


def ends_cleanly(text: str) -> bool:
    return text.rstrip().endswith((".", "!", "?", ";", "Überschrift"))


def test_split_sentences_respects_abbreviations_and_dates() -> None:
    text = " ".join(SENTENCES)
    assert split_sentences(text) == SENTENCES


@pytest.mark.parametrize("chunker", [RecursiveChunker(300, 60), SectionChunker(300)])
def test_no_mid_sentence_cuts_on_normal_text(chunker: RecursiveChunker | SectionChunker) -> None:
    chunks = chunker.chunk(NORMAL)
    assert len(chunks) > 3
    for c in chunks:
        assert ends_cleanly(c.content), f"cut mid-sentence: ...{c.content[-60:]!r}"
        for sentence in SENTENCES:  # every sentence is either fully inside or absent
            head = sentence[:25]
            if head in c.content:
                assert sentence in c.content


@pytest.mark.parametrize(
    "chunker", [FixedChunker(200, 50), RecursiveChunker(200, 50), SectionChunker(200)]
)
def test_chunks_respect_size_limit(
    chunker: FixedChunker | RecursiveChunker | SectionChunker,
) -> None:
    assert all(len(c.content) <= 200 for c in chunker.chunk(NORMAL))


def test_section_chunker_repeats_heading_and_never_crosses_sections() -> None:
    chunks = SectionChunker(250).chunk(NORMAL)
    for c in chunks:
        assert c.section is not None
        assert c.content.startswith(f"{c.section} – Überschrift")
        other = {"§ 1 AO", "§ 2 AO", "§ 3 AO"} - {c.section}
        assert not any(f"{o} –" in c.content for o in other)
    assert sum(c.section == "§ 2 AO" for c in chunks) > 1  # long section was split


def test_fixed_chunker_is_structure_blind_with_overlap() -> None:
    chunks = FixedChunker(100, 20).chunk(NORMAL)
    assert chunks[0].content[-20:].strip() in chunks[1].content
    # The window crosses section boundaries (that is the point of the comparison).
    assert any("§ 2 AO –" in c.content and c.section == "§ 1 AO" for c in chunks)


def test_recursive_overlap_carries_whole_pieces() -> None:
    pieces = ["aaaa.", "bbbb.", "cccc.", "dddd."]
    merged = merge_pieces(pieces, size=14, overlap=6, sep=" ")
    assert merged == ["aaaa. bbbb.", "bbbb. cccc.", "cccc. dddd."]


def test_chunk_metadata_and_stable_hash() -> None:
    a = SectionChunker(300).chunk(NORMAL)
    b = SectionChunker(300).chunk(NORMAL)
    assert [c.content_hash for c in a] == [c.content_hash for c in b]
    assert {c.source for c in a} == {"test_doc"} and {c.owner for c in a} == {"public"}
    assert [c.chunk_no for c in a] == list(range(len(a)))


def test_chunker_from_name() -> None:
    assert chunker_from_name("section_800") == SectionChunker(800)
    assert chunker_from_name("recursive_800_100") == RecursiveChunker(800, 100)
    assert chunker_from_name("fixed_500") == FixedChunker(500, 0)
    with pytest.raises(ValueError):
        chunker_from_name("magic_5")
    with pytest.raises(ValueError):
        FixedChunker(100, 100)
