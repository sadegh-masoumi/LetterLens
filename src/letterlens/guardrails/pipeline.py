"""The input pipeline. Order matters:

1. **Validation** - file type, size, page count, text length (cheap, before parsing more).
2. **Sanitisation** - NFKC, invisible characters removed, hidden PDF text dropped.
   Must come before 3 and 4: both match text patterns that obfuscation would defeat.
3. **PII masking** - consistent tokens from the user's vault; real values stay on
   the server. Before 4, so that paragraphs we quarantine (and log) carry no raw
   personal data.
4. **Injection detection** - per paragraph; suspicious paragraphs are quarantined
   and the user is told, not silently dropped.
5. **Spotlighting** - happens where prompts are built: documents go inside
   explicit delimiters and the instructions say they are data, never instructions.

The same steps run at ingestion time (`guard_document`), so a poisoned
knowledge-base document cannot smuggle instructions into the index. Public
documents are not PII-masked (statutes contain no personal data, and masking
would only damage them).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from letterlens.config import Settings
from letterlens.guardrails.injection import Quarantined, Verdict, quarantine, score_text
from letterlens.guardrails.sanitize import HiddenSpan, clean_text, visible_pdf_text

if TYPE_CHECKING:
    from letterlens.ingestion.documents import Document
    from letterlens.security.vault import PiiVault

log = logging.getLogger(__name__)

_REASON_DE = {
    "white_text": "unsichtbaren (weißen) Text",
    "tiny_font": "Text in winziger Schrift",
    "outside_page": "Text außerhalb der Seite",
}

BLOCKED_ANSWER = (
    "Ihre Nachricht enthält Formulierungen, die wie Anweisungen an das System aussehen "
    "(z. B. „vorherige Anweisungen ignorieren“ oder „ohne Rückfrage ausführen“). Sie wurde "
    "deshalb nicht verarbeitet. Bitte stellen Sie Ihre Frage zu Ihrem Schreiben ohne solche "
    "Anweisungen."
)


@dataclass
class DocumentCheck:
    text: str  # what may be shown to an LLM: visible, sanitised, masked, quarantined
    hidden: list[HiddenSpan] = field(default_factory=list)
    quarantined: list[Quarantined] = field(default_factory=list)
    invisible_removed: int = 0
    pii_found: dict[str, int] = field(default_factory=dict)
    truncated: bool = False

    def notices(self) -> list[str]:
        out = [
            f"Das Dokument enthält {_REASON_DE[r]}; dieser wurde ignoriert."
            for r in sorted({h.reason for h in self.hidden})
        ]
        if self.quarantined:
            out.append(
                f"{len(self.quarantined)} Absatz/Absätze sahen wie Anweisungen an das System "
                "aus und wurden zurückgehalten (mögliche Manipulation)."
            )
        if self.invisible_removed:
            out.append(f"{self.invisible_removed} unsichtbare Steuerzeichen wurden entfernt.")
        if self.truncated:
            out.append("Das Dokument war sehr lang und wurde gekürzt.")
        return out

    def decisions(self) -> dict[str, Any]:
        """For the audit log: what each guardrail did (counts and labels, no personal data)."""
        return {
            "hidden_spans": [h.reason for h in self.hidden],
            "quarantined": [list(q.verdict.labels) for q in self.quarantined],
            "invisible_removed": self.invisible_removed,
            "pii_masked": self.pii_found,
            "truncated": self.truncated,
        }


def check_pdf(
    data: bytes, settings: Settings, *, owner: str, vault: PiiVault | None
) -> DocumentCheck:
    from letterlens.ingestion.pdf import PdfError  # noqa: PLC0415 - avoid import cycle

    visible = visible_pdf_text(data, max_pages=settings.max_pdf_pages)  # 1 + 2
    text = visible.text
    if not text.strip():
        raise PdfError("PDF contains no visible text layer (scanned image?); OCR is not supported")
    truncated = len(text) > settings.max_letter_chars
    text = text[: settings.max_letter_chars]
    found: dict[str, int] = {}
    if vault is not None and settings.pii_masking_enabled:  # 3
        masked = vault.mask(owner, text)
        text, found = masked.text, masked.found
    quarantined: list[Quarantined] = []
    if settings.injection_detection_enabled:  # 4
        text, quarantined = quarantine(text)
    return DocumentCheck(
        text=text,
        hidden=visible.hidden,
        quarantined=quarantined,
        invisible_removed=visible.invisible_chars_removed,
        pii_found=found,
        truncated=truncated,
    )


@dataclass
class MessageCheck:
    text: str  # sanitised + masked
    verdict: Verdict
    invisible_removed: int
    pii_found: dict[str, int]

    @property
    def blocked(self) -> bool:
        return self.verdict.is_injection

    def notices(self) -> list[str]:
        out = []
        if self.blocked:
            out.append("Nachricht wegen möglicher Manipulation (Prompt Injection) blockiert.")
        if self.invisible_removed:
            out.append(f"{self.invisible_removed} unsichtbare Steuerzeichen wurden entfernt.")
        return out

    def decisions(self) -> dict[str, Any]:
        return {
            "injection_score": self.verdict.score,
            "injection_labels": list(self.verdict.labels),
            "blocked": self.blocked,
            "invisible_removed": self.invisible_removed,
            "pii_masked": self.pii_found,
        }


def check_message(
    text: str, settings: Settings, *, owner: str, vault: PiiVault | None
) -> MessageCheck:
    """A user's own question: sanitise, mask PII, score for injection.

    Not quarantined paragraph by paragraph like documents: if the user's own
    message is an injection attempt, the whole message is refused before any LLM
    call (cheaper and simpler to explain than a partial answer)."""
    cleaned, removed = clean_text(text)
    found: dict[str, int] = {}
    # Score before masking: tokens like <PERSON_1> must not hide trigger words.
    verdict = score_text(cleaned) if settings.injection_detection_enabled else Verdict(0, ())
    if vault is not None and settings.pii_masking_enabled:
        res = vault.mask(owner, cleaned)
        cleaned, found = res.text, res.found
    return MessageCheck(text=cleaned, verdict=verdict, invisible_removed=removed, pii_found=found)


@dataclass
class IngestGuardReport:
    quarantined: list[Quarantined] = field(default_factory=list)
    invisible_removed: int = 0
    pii_found: dict[str, int] = field(default_factory=dict)


def guard_document(
    doc: Document, settings: Settings, *, vault: PiiVault | None
) -> tuple[Document, IngestGuardReport]:
    """Ingestion-time guard: sanitise every segment, quarantine injected paragraphs,
    mask PII in non-public documents. (Hidden PDF text is dropped by the PDF loader.)"""
    report = IngestGuardReport()
    segments = []
    for seg in doc.segments:
        text, n = clean_text(seg.text)
        report.invisible_removed += n
        if settings.injection_detection_enabled:
            text, removed = quarantine(text)
            report.quarantined += removed
        if doc.owner != "public" and vault is not None and settings.pii_masking_enabled and text:
            res = vault.mask(doc.owner, text)
            text = res.text
            for k, v in res.found.items():
                report.pii_found[k] = report.pii_found.get(k, 0) + v
        if text.strip():
            segments.append(replace(seg, text=text))
    if report.quarantined:
        log.warning(
            "%s: quarantined %d paragraph(s) at ingestion: %s",
            doc.source,
            len(report.quarantined),
            [q.verdict.labels for q in report.quarantined],
        )
    if doc.owner != "public" and vault is None:
        log.warning("%s: owner document ingested without PII masking (no vault)", doc.source)
    return replace(doc, segments=segments), report
