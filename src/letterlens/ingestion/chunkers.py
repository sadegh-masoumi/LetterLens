"""Three chunking strategies behind one interface (written by hand on purpose).

A chunk is the unit we embed, search and cite. Its size is a trade-off:
small chunks match a question precisely but lose context; large chunks keep
context but dilute the embedding and waste prompt tokens.

* `FixedChunker(size, overlap)`: slide a window of `size` characters over the
  whole document. Simple and structure-blind: cuts mid-sentence and mixes
  the end of one § with the start of the next.
* `RecursiveChunker(size, overlap)`: split on the largest natural boundary
  that fits (paragraph -> sentence -> hard split), then greedily merge pieces
  up to `size`. Never cuts inside a sentence unless one sentence is > size.
  Still structure-blind across §§.
* `SectionChunker(max_size)`: never crosses a section (§ / heading) boundary,
  splits long sections recursively and **repeats the section heading** at the
  top of every sub-chunk, so "(3) ... " fragments still say which § they are.

Sizes are in characters (German averages ~4 characters per token).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Protocol

from letterlens.ingestion.documents import Document, Segment


@dataclass(frozen=True)
class Chunk:
    source: str
    owner: str
    lang: str
    page: int | None
    section: str | None
    chunk_no: int
    content: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(f"{self.page}|{self.section}|{self.content}".encode()).hexdigest()


class Chunker(Protocol):
    @property
    def name(self) -> str: ...

    def chunk(self, doc: Document) -> list[Chunk]: ...


# --------------------------------------------------------------------------
# Sentence splitting for German legal text
# --------------------------------------------------------------------------

# A period after these does not end a sentence ("Abs. 2", "z. B.", "Nr. 5").
# Law names ("AO", "BGB") are written without a period, so "... § 90 AO." does end one.
_ABBREVIATIONS = {
    "abs", "nr", "s", "satz", "z", "b", "bzw", "vgl", "ggf", "inkl", "ca", "art",
    "u", "a", "d", "h", "i", "v", "m", "e", "st", "str", "dr", "ff", "f", "etc",
    "lit", "buchst", "anh", "anl", "kap", "tz", "rz", "rn", "zzgl", "evtl", "sog", "gem",
    "abschn", "aufl", "bspw", "einschl", "gez", "jan", "feb", "okt", "nov", "dez", "sept",
}  # fmt: skip
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[\"„(]?[A-ZÄÖÜ0-9§])")


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? ; followed by whitespace and an upper-case start, unless the
    period follows a known abbreviation or a number ('am 15.12. 2026')."""
    out: list[str] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        before = text[start : m.start()]
        last_word = re.split(r"[\s(]", before)[-1].rstrip(".").lower()
        # "15.12." (date) or "3." (enumeration) do not end a sentence either.
        if before.endswith(".") and (
            last_word in _ABBREVIATIONS or re.fullmatch(r"[\d.]+", last_word)
        ):
            continue
        out.append(text[start : m.start()].strip())
        start = m.end()
    out.append(text[start:].strip())
    return [s for s in out if s]


def _hard_split(text: str, size: int) -> list[str]:
    """Last resort: cut at the last space before `size`."""
    pieces = []
    while len(text) > size:
        cut = text.rfind(" ", 0, size)
        cut = cut if cut > size // 2 else size
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    return [*pieces, text] if text else pieces


def split_to_fit(text: str, size: int) -> list[str]:
    """Paragraph -> sentence -> hard split, until every piece is <= size."""
    if len(text) <= size:
        return [text]
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) > 1:
        return [piece for p in paras for piece in split_to_fit(p, size)]
    sentences = split_sentences(text)
    if len(sentences) > 1:
        return [piece for s in sentences for piece in split_to_fit(s, size)]
    return _hard_split(text, size)


def merge_pieces(pieces: list[str], size: int, overlap: int, sep: str = "\n\n") -> list[str]:
    """Greedily pack pieces into chunks <= size; start each new chunk with the
    trailing pieces of the previous one (up to `overlap` characters)."""
    chunks: list[list[str]] = []
    current: list[str] = []
    length = 0
    for piece in pieces:
        if current and length + len(sep) + len(piece) > size:
            chunks.append(current)
            # Overlap: carry whole pieces (sentences/paragraphs) from the end.
            carried: list[str] = []
            carried_len = 0
            for prev in reversed(current):
                if carried_len + len(prev) > overlap:
                    break
                carried.insert(0, prev)
                carried_len += len(prev) + len(sep)
            current, length = carried, max(carried_len - len(sep), 0)
            if current and length + len(sep) + len(piece) > size:
                current, length = [], 0  # overlap would push us over the limit: drop it
        current.append(piece)
        length += (len(sep) if length else 0) + len(piece)
    if current:
        chunks.append(current)
    return [sep.join(c) for c in chunks]


# --------------------------------------------------------------------------
# Whole-document text with an offset map (for the structure-blind chunkers)
# --------------------------------------------------------------------------


def _flatten(doc: Document) -> tuple[str, list[tuple[int, Segment]]]:
    parts, starts, pos = [], [], 0
    for seg in doc.segments:
        starts.append((pos, seg))
        parts.append(seg.text)
        pos += len(seg.text) + 2
    return "\n\n".join(parts), starts


def _segment_at(starts: list[tuple[int, Segment]], offset: int) -> Segment:
    current = starts[0][1]
    for pos, seg in starts:
        if pos > offset:
            break
        current = seg
    return current


def _make_chunks(doc: Document, texts_and_segs: list[tuple[str, Segment]]) -> list[Chunk]:
    return [
        Chunk(
            source=doc.source,
            owner=doc.owner,
            lang=doc.lang,
            page=seg.page,
            section=seg.section,
            chunk_no=i,
            content=text,
        )
        for i, (text, seg) in enumerate(texts_and_segs)
        if text.strip()
    ]


@dataclass(frozen=True)
class FixedChunker:
    size: int
    overlap: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.overlap < self.size:
            raise ValueError("overlap must be >= 0 and < size")

    @property
    def name(self) -> str:
        return f"fixed_{self.size}_{self.overlap}"

    def chunk(self, doc: Document) -> list[Chunk]:
        text, starts = _flatten(doc)
        step = self.size - self.overlap
        out = []
        for start in range(0, max(len(text) - self.overlap, 1), step):
            out.append((text[start : start + self.size].strip(), _segment_at(starts, start)))
        return _make_chunks(doc, out)


@dataclass(frozen=True)
class RecursiveChunker:
    size: int
    overlap: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.overlap < self.size:
            raise ValueError("overlap must be >= 0 and < size")

    @property
    def name(self) -> str:
        return f"recursive_{self.size}_{self.overlap}"

    def chunk(self, doc: Document) -> list[Chunk]:
        text, starts = _flatten(doc)
        chunks = merge_pieces(split_to_fit(text, self.size), self.size, self.overlap)
        out, cursor = [], 0
        for c in chunks:
            # Locate the chunk in the full text to find its page/section.
            first_piece = c.split("\n\n", 1)[0][:50]
            found = text.find(first_piece, max(cursor - self.overlap - 50, 0))
            offset = found if found >= 0 else cursor
            cursor = offset + 1
            out.append((c, _segment_at(starts, offset)))
        return _make_chunks(doc, out)


@dataclass(frozen=True)
class SectionChunker:
    max_size: int

    @property
    def name(self) -> str:
        return f"section_{self.max_size}"

    def _sections(self, doc: Document) -> list[tuple[Segment, list[str]]]:
        """Group consecutive segments with the same section (PDF blocks -> one section)."""
        groups: list[tuple[Segment, list[str]]] = []
        for seg in doc.segments:
            if groups and groups[-1][0].section == seg.section and seg.section is not None:
                groups[-1][1].append(seg.text)
            else:
                groups.append((seg, [seg.text]))
        return groups

    def chunk(self, doc: Document) -> list[Chunk]:
        out: list[tuple[str, Segment]] = []
        for first, texts in self._sections(doc):
            body = "\n\n".join(texts)
            heading = first.heading
            if heading and body.startswith(heading):
                body = body[len(heading) :].strip()
            prefix = f"{heading}\n\n" if heading else ""
            budget = max(self.max_size - len(prefix), self.max_size // 2)
            for piece in merge_pieces(split_to_fit(body, budget), budget, overlap=0):
                out.append((f"{prefix}{piece}", first))
        return _make_chunks(doc, out)


def chunker_from_name(name: str) -> Chunker:
    """`section_800`, `recursive_800_100`, `fixed_500_50` -> chunker."""
    parts = name.split("_")
    kind, nums = parts[0], [int(p) for p in parts[1:]]
    if kind == "section" and len(nums) == 1:
        return SectionChunker(nums[0])
    if kind == "recursive" and len(nums) in (1, 2):
        return RecursiveChunker(*nums)
    if kind == "fixed" and len(nums) in (1, 2):
        return FixedChunker(*nums)
    raise ValueError(f"unknown chunker spec {name!r}")
