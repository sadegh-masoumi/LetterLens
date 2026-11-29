"""Load sources into `Document`s: a list of `Segment`s that carry page and section.

Two loaders:

* `load_statute`: official XML from gesetze-im-internet.de -> one segment per §.
  Statutes have no pages, so `page` is None and citations use the section.
* `load_pdf`: any PDF (Merkblätter, users' own documents) -> one segment per
  text block, cleaned (headers/footers, hyphenation, Unicode) and tagged with
  page number and the most recent heading seen.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

import pymupdf

from letterlens.guardrails.sanitize import visible_page_blocks
from letterlens.ingestion.sources import PdfSource, StatuteSource

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Segment:
    text: str
    page: int | None = None
    section: str | None = None  # short label used in citations, e.g. "§ 162 AO"
    heading: str | None = None  # full heading, e.g. "§ 162 AO – Schätzung von ..."


@dataclass(frozen=True)
class Document:
    source: str  # stable id, e.g. "ao_schaetzung" or "letter_<uuid>"
    title: str
    owner: str  # "public" or a user id
    lang: str = "de"
    segments: list[Segment] = field(default_factory=list)

    @property
    def content_hash(self) -> str:
        h = hashlib.sha256()
        for s in self.segments:
            h.update(f"{s.page}|{s.section}|{s.text}\x00".encode())
        return h.hexdigest()


# --------------------------------------------------------------------------
# Text cleaning (shared)
# --------------------------------------------------------------------------

_PAGE_NUMBER_LINE = re.compile(
    r"^\s*(?:-\s*)?(?:Seite\s+)?\d+\s*(?:(?:von|/)\s*\d+)?(?:\s*-)?\s*$", re.IGNORECASE
)
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


def normalise(text: str) -> str:
    """NFKC (e.g. ligature 'ﬁ' -> 'fi', non-breaking space -> space) and tidy whitespace.

    Paragraph breaks (blank lines) are kept; runs of spaces collapse to one.
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def dehyphenate(text: str) -> str:
    """Join words split across lines: 'Besteuerungs-\\ngrundlagen' -> 'Besteuerungsgrundlagen'.

    Only when the next line starts lower-case, so 'Miet- und Nebenkosten'
    style compounds that continue upper-case keep their hyphen.
    """
    return _HYPHEN_BREAK.sub(
        lambda m: m.group(1) + m.group(2) if m.group(2).islower() else m.group(0), text
    )


def strip_repeated_lines(pages: list[list[str]], min_share: float = 0.5) -> list[list[str]]:
    """Drop page-number lines and lines that repeat on many pages (running headers/footers)."""
    if len(pages) >= 3:
        counts = Counter(line.strip() for lines in pages for line in set(lines) if line.strip())
        repeated = {line for line, n in counts.items() if n / len(pages) >= min_share}
    else:
        repeated = set()
    return [
        [ln for ln in lines if ln.strip() not in repeated and not _PAGE_NUMBER_LINE.match(ln)]
        for lines in pages
    ]


# --------------------------------------------------------------------------
# Statutes (XML)
# --------------------------------------------------------------------------

_BLOCK_TAGS = {"P", "DL", "DT", "DD", "LA", "Title", "Content", "row", "entry"}


def _xml_text(el: ET.Element) -> str:
    """Text of an element; block-like children (list items, rows) get separating spaces."""
    parts = [el.text or ""]
    for child in el:
        inner = _xml_text(child)
        parts.append(f" {inner} " if child.tag in _BLOCK_TAGS else inner)
        parts.append(child.tail or "")
    return "".join(parts)


def _section_key(enbez: str) -> str | None:
    m = re.fullmatch(r"§\s*(\d+[a-z]?)", enbez.strip())
    return m.group(1) if m else None


def load_statute(source: StatuteSource) -> Document:
    with zipfile.ZipFile(source.raw_path) as zf:
        xml_name = next(n for n in zf.namelist() if n.endswith(".xml"))
        root = ET.fromstring(zf.read(xml_name))

    found: dict[str, Segment] = {}
    wanted = set(source.sections)
    for norm in root.iter("norm"):
        enbez = norm.findtext("metadaten/enbez") or ""
        key = _section_key(enbez)
        if key not in wanted:
            continue
        titel = " ".join((norm.findtext("metadaten/titel") or "").split())
        label = f"§ {key} {source.abbr}"
        heading = f"{label} – {titel}" if titel else label
        content = norm.find("textdaten/text/Content")
        paras = (
            [" ".join(_xml_text(p).split()) for p in content.findall("P")]
            if content is not None
            else []
        )
        body = "\n\n".join(p for p in paras if p)
        found[key] = Segment(text=normalise(f"{heading}\n\n{body}"), section=label, heading=heading)

    missing = wanted - found.keys()
    if missing:
        raise ValueError(f"{source.id}: sections not found in {source.law}: {sorted(missing)}")
    # Keep the order given in sources.yaml.
    return Document(
        source=source.id,
        title=source.title,
        owner="public",
        segments=[found[k] for k in source.sections],
    )


# --------------------------------------------------------------------------
# PDFs
# --------------------------------------------------------------------------

_HEADING = re.compile(
    r"^(§\s*\d+[a-z]?\b.{0,100}|(?:\d+\.){1,3}\s*[A-ZÄÖÜ][^\n]{2,80}|[A-ZÄÖÜ][A-ZÄÖÜ \-]{4,60})$"
)


def is_heading(block: str) -> bool:
    """Short single-line blocks like '§ 3 Fristen', '2.1 Belege' or 'WICHTIGE HINWEISE'."""
    return "\n" not in block and len(block) <= 110 and bool(_HEADING.match(block))


def load_pdf_bytes(data: bytes, *, source: str, title: str, owner: str) -> Document:
    doc = pymupdf.open(stream=data, filetype="pdf")
    with doc:
        page_blocks: list[list[str]] = []
        for i in range(doc.page_count):
            # Paragraph-like text regions in reading order, *visible text only*: white,
            # tiny or off-page text is dropped here (Phase 5), before chunking.
            blocks, hidden = visible_page_blocks(doc[i], i + 1)
            if hidden:
                log.warning(
                    "%s p.%d: dropped hidden text (%s)",
                    source,
                    i + 1,
                    sorted({h.reason for h in hidden}),
                )
            page_blocks.append(blocks)

    # Treat each block's lines for header/footer detection.
    line_pages = [[ln for blk in blocks for ln in blk.splitlines()] for blocks in page_blocks]
    keep = [set(lines) for lines in strip_repeated_lines(line_pages)]

    segments: list[Segment] = []
    current: str | None = None
    for page_no, (blocks, kept) in enumerate(zip(page_blocks, keep, strict=True), start=1):
        for blk in blocks:
            lines = [ln for ln in blk.splitlines() if ln in kept]
            text = normalise(dehyphenate("\n".join(lines)))
            if not text:
                continue
            one_line = " ".join(text.split())
            if is_heading(one_line):
                current = one_line
            # Lines inside a block are soft wraps: join them into one paragraph.
            segments.append(Segment(text=one_line, page=page_no, section=current, heading=current))
    return Document(source=source, title=title, owner=owner, segments=segments)


def load_pdf(source: PdfSource) -> Document:
    return load_pdf_bytes(
        source.raw_path.read_bytes(), source=source.id, title=source.title, owner="public"
    )


def load_public_document(source: StatuteSource | PdfSource) -> Document:
    return load_statute(source) if isinstance(source, StatuteSource) else load_pdf(source)


def load_pdf_file(path: Path, *, owner: str) -> Document:
    return load_pdf_bytes(path.read_bytes(), source=path.stem, title=path.name, owner=owner)
