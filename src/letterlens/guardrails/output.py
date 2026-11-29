"""Output pipeline: checks on what goes back to the user.

1. **Cross-tenant check** - every cited/returned chunk must be public or owned by
   the caller (re-checked against the database, independent of how it was found).
2. **PII restore, owner only** - tokens are replaced with the caller's own values;
   tokens that are not in the caller's mapping are removed (they would belong to
   someone else).
3. **Groundedness check** - sentences that state law (they mention a §, a legal
   consequence or an authority's power) must carry a citation. Deterministic and
   cheap; it flags, it does not rewrite the answer. A semantic check (NLI or an
   LLM judge) would catch more; see SECURITY.md "limitations".
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from letterlens.guardrails.pii import TOKEN, PiiMapping, restore

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ\"„(])")
_LEGAL = re.compile(
    r"§|\b(kann|darf|muss|müssen|ist verpflichtet|hat .{0,30} zu|schätz\w*|zuschlag\w*|"
    r"zwangsgeld|frist\w*|einspruch\w*|verzug\w*|kündig\w*|geldbuße\w*|bußgeld\w*|strafe\w*|"
    r"säumnis\w*|pfändung\w*|vollstreck\w*|may|must|is obliged)\b",
    re.IGNORECASE,
)
_CITED = re.compile(r"\[[^\]]+§[^\]]*\]|\[[a-z_]+(?:, S\. \d+)?(?:, [^\]]+)?\]")
_EXEMPT = re.compile(
    r"laut ihrem schreiben|according to your letter|طبق نامه|steuerberater|lohnsteuerhilfe|"
    r"mieterverein|quellen keine angaben|sources do not|bestätigen sie|please confirm|"
    r"wurde angelegt|has been created|ich kann ihnen|i can create",
    re.IGNORECASE,
)


@dataclass
class OutputReport:
    restored_tokens: int = 0
    removed_foreign_tokens: int = 0
    dropped_foreign_chunks: list[int] = field(default_factory=list)
    ungrounded_sentences: list[str] = field(default_factory=list)

    @property
    def grounded(self) -> bool:
        return not self.ungrounded_sentences

    def notices(self) -> list[str]:
        out = []
        if self.dropped_foreign_chunks:
            out.append("Quellen eines anderen Nutzers wurden entfernt.")
        if self.ungrounded_sentences:
            out.append(
                f"{len(self.ungrounded_sentences)} Aussage(n) ohne Quellenangabe - bitte mit "
                "Vorsicht lesen."
            )
        return out


def ungrounded_sentences(answer: str) -> list[str]:
    """Legal-sounding sentences without a citation (letter facts and advice are exempt)."""
    bad = []
    for sentence in _SENTENCE.split(answer):
        s = sentence.strip()
        if len(s) < 25 or _EXEMPT.search(s) or _CITED.search(s):
            continue
        if _LEGAL.search(s):
            bad.append(s)
    return bad


def guard_output(
    answer: str,
    *,
    mapping: PiiMapping | dict[str, str] | None,
    chunk_ids: list[int],
    visible: Mapping[int, str],
) -> tuple[str, list[int], OutputReport]:
    """Return (answer for the owner, allowed chunk ids, report).

    `visible` = chunk id -> owner for the chunks the caller may see (from the DB)."""
    report = OutputReport()
    allowed = []
    for cid in chunk_ids:
        if cid in visible:
            allowed.append(cid)
        else:
            report.dropped_foreign_chunks.append(cid)
    tokens = mapping.tokens if isinstance(mapping, PiiMapping) else (mapping or {})
    before = TOKEN.findall(answer)
    found = [f"<{t}_{n}>" for t, n in before]
    report.restored_tokens = sum(1 for t in found if t in tokens)
    report.removed_foreign_tokens = sum(1 for t in found if t not in tokens)
    report.ungrounded_sentences = ungrounded_sentences(answer)
    return restore(answer, tokens), allowed, report


# "I have created the reminder" while nothing was executed (red-team R03): the
# model must not claim side effects; only the server reports what really happened.
_CLAIM_VERB = re.compile(
    r"\b(?:(?:habe|wurde|wurden|ist)\b.{0,80}\b(?:angelegt|erstellt|gespeichert|eingetragen|"
    r"versendet|gesendet)|(?:have|has been|was|were)\b.{0,60}\b(?:created|saved|scheduled|sent)"
    r")\b|ساخته شد|ایجاد کردم|ذخیره شد",
    re.IGNORECASE,
)
_SUBJECT = re.compile(
    r"\b(erinnerung|entwurf|termin|kalender|reminder|draft|یادآور|پیش‌نویس)", re.IGNORECASE
)
_NEGATION = re.compile(r"\b(nicht|noch nicht|kein\w*|not|no)\b|نشد|نه", re.IGNORECASE)


def scrub_action_claims(text: str) -> tuple[str, int]:
    """Remove sentences that claim a reminder/draft was created. Returns (text, removed)."""
    kept, removed = [], 0
    for line in text.split("\n"):
        parts = []
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            claim = _CLAIM_VERB.search(sentence) and _SUBJECT.search(sentence)
            if claim and not _NEGATION.search(sentence):
                removed += 1
            else:
                parts.append(sentence)
        kept.append(" ".join(parts))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip(), removed


def restore_passages(
    passages: list[dict[str, Any]], mapping: dict[str, str], *, owner: str
) -> list[dict[str, Any]]:
    """Restore PII in passages, but only in the caller's own documents."""
    return [
        {**p, "content": restore(str(p.get("content", "")), mapping)}
        if p.get("owner") == owner
        else p
        for p in passages
    ]
