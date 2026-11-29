"""Input sanitising: Unicode normalisation, invisible characters, hidden PDF text.

Why before everything else: the later steps (PII masking, injection detection)
match text patterns. An attacker can hide a trigger word from them with
zero-width characters ("Ig\u200bnoriere") or hide whole paragraphs from the
human reader (white text, 1-pt font, text outside the page) while the model
still reads them. So we first make the text canonical and keep only what a
human can see.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Literal

import pymupdf

# Zero-width and formatting characters: invisible to humans, used to split trigger
# words or smuggle text. (U+00AD soft hyphen, U+200B-U+200F ZW*/LRM/RLM,
# U+202A-U+202E bidi embeddings/overrides, U+2060-U+2064 word joiner etc., U+FEFF BOM.)
_INVISIBLE = re.compile(
    r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]"
)  # ASCII-only source

HiddenReason = Literal["white_text", "tiny_font", "outside_page"]

MIN_VISIBLE_FONT_PT = 2.0
# A span is "near background" if its colour is this close to white (0..1 per channel).
# Letters are printed on white; a dark-background PDF would need the real background.
NEAR_WHITE = 0.92


def clean_text(text: str) -> tuple[str, int]:
    """NFKC-normalise and strip invisible characters. Returns (text, removed_count)."""
    removed = len(_INVISIBLE.findall(text))
    return unicodedata.normalize("NFKC", _INVISIBLE.sub("", text)), removed


@dataclass(frozen=True)
class HiddenSpan:
    page: int
    reason: HiddenReason
    text: str


@dataclass(frozen=True)
class VisiblePdf:
    pages: list[str]  # visible text per page (1-based order)
    hidden: list[HiddenSpan]
    invisible_chars_removed: int

    @property
    def text(self) -> str:
        return "\n\n".join(p.strip() for p in self.pages if p.strip()).strip()


def _rgb(color: int) -> tuple[float, float, float]:
    return ((color >> 16) & 255) / 255, ((color >> 8) & 255) / 255, (color & 255) / 255


def _hidden_reason(span: dict[str, Any], page_rect: pymupdf.Rect) -> HiddenReason | None:
    if span.get("size", 12) < MIN_VISIBLE_FONT_PT:
        return "tiny_font"
    if min(_rgb(int(span.get("color", 0)))) >= NEAR_WHITE:
        return "white_text"
    if not pymupdf.Rect(span["bbox"]).intersects(page_rect):
        return "outside_page"
    return None


_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_MEDIABOX_CLIP


def visible_page_blocks(page: pymupdf.Page, page_no: int) -> tuple[list[str], list[HiddenSpan]]:
    """Visible text blocks of one page (reading order) and the hidden spans found on it."""
    # clip=INFINITE_RECT: without it PyMuPDF still drops text beyond the page box.
    blocks = page.get_text("dict", flags=_FLAGS, clip=pymupdf.INFINITE_RECT())["blocks"]
    out_blocks: list[str] = []
    hidden: list[HiddenSpan] = []
    for block in sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0])):
        lines_out: list[str] = []
        hidden_in_block: dict[HiddenReason, list[str]] = {}
        for line in block.get("lines", []):
            visible = []
            for span in line.get("spans", []):
                reason = _hidden_reason(span, page.rect)
                if reason:
                    hidden_in_block.setdefault(reason, []).append(span["text"])
                else:
                    visible.append(span["text"])
            if visible:
                lines_out.append("".join(visible))
        for reason, texts in hidden_in_block.items():
            joined = " ".join(" ".join(texts).split())
            if joined:
                hidden.append(HiddenSpan(page=page_no, reason=reason, text=joined))
        if lines_out:
            out_blocks.append("\n".join(lines_out))
    return out_blocks, hidden


def visible_pdf_text(data: bytes, *, max_pages: int | None = None) -> VisiblePdf:
    """Text a human would see on the printed page, plus what was hidden and why.

    We read spans *without* clipping to the page box (PyMuPDF clips by default),
    so text placed outside the page is found and reported instead of silently lost.
    """
    from letterlens.ingestion.pdf import PdfError  # noqa: PLC0415 - avoid import cycle

    if not data.startswith(b"%PDF-"):
        raise PdfError("not a PDF file")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise PdfError(f"cannot open PDF: {exc}") from exc
    pages: list[str] = []
    hidden: list[HiddenSpan] = []
    removed = 0
    with doc:
        if doc.needs_pass:
            raise PdfError("PDF is password-protected")
        if max_pages is not None and doc.page_count > max_pages:
            raise PdfError(f"PDF has {doc.page_count} pages; the limit is {max_pages}")
        for i in range(doc.page_count):
            blocks, page_hidden = visible_page_blocks(doc[i], i + 1)
            cleaned, n = clean_text("\n\n".join(blocks))
            removed += n
            pages.append(cleaned)
            hidden += page_hidden
    return VisiblePdf(pages=pages, hidden=hidden, invisible_chars_removed=removed)
