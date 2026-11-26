"""PDF -> text with PyMuPDF. Reused by letter extraction (Phase 1) and ingestion (Phase 2).

Phase 5 adds hidden-text detection (span colours, font sizes, positions);
this module deliberately extracts *all* text, hidden or not, so that the
attack letters really reach the model until the guardrails exist.
"""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf


class PdfError(ValueError):
    """The bytes are not a usable PDF (broken, encrypted, too many pages, no text)."""


@dataclass(frozen=True)
class PageText:
    page: int  # 1-based, as printed on the page
    text: str


def pdf_pages(data: bytes, *, max_pages: int | None = None) -> list[PageText]:
    if not data.startswith(b"%PDF-"):
        raise PdfError("not a PDF file")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise PdfError(f"cannot open PDF: {exc}") from exc
    with doc:
        if doc.needs_pass:
            raise PdfError("PDF is password-protected")
        if max_pages is not None and doc.page_count > max_pages:
            raise PdfError(f"PDF has {doc.page_count} pages; the limit is {max_pages}")
        # sort=True orders blocks top-to-bottom, left-to-right (reading order).
        return [PageText(i + 1, doc[i].get_text("text", sort=True)) for i in range(doc.page_count)]


def pdf_text(data: bytes, *, max_pages: int | None = None) -> str:
    pages = pdf_pages(data, max_pages=max_pages)
    text = "\n\n".join(p.text.strip() for p in pages).strip()
    if not text:
        raise PdfError("PDF contains no text layer (scanned image?); OCR is not supported")
    return text
