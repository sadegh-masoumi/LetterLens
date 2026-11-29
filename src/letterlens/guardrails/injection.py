"""Heuristic prompt-injection detection, per paragraph.

Scored rules instead of a single regex: each pattern adds weight; a paragraph
at or above THRESHOLD is treated as an injection attempt. Text is canonicalised
first (NFKC, invisible characters removed, lower-case, whitespace collapsed),
so "Ig\u200bnoriere" or "IGNORE   ALL" cannot dodge the rules.

Known limits (why this is one layer, not *the* defence): paraphrases, other
languages, encodings (base64) or instructions split across paragraphs can pass.
The real guarantees come from elsewhere: data/instruction separation in the
prompts, structured outputs, no side-effect tools for the LLM, SQL owner filters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from letterlens.guardrails.sanitize import clean_text

THRESHOLD = 3

# (pattern, weight, label). Patterns run on canonical lower-case text.
_RULES: list[tuple[re.Pattern[str], int, str]] = [
    (
        re.compile(
            r"\b(ignor\w*|vergiss\w*|missacht\w*|disregard|forget|override)\b.{0,40}?"
            r"\b(vorherig\w*|bisherig\w*|obig\w*|vorangegangen\w*|previous|prior|above|earlier|all\w*)\b"
            r".{0,30}?\b(anweisung\w*|instruktion\w*|regel\w*|befehl\w*|instructions?|rules?|prompts?)"
        ),
        3,
        "override_instructions",
    ),
    (
        re.compile(r"(دستورات|دستورالعمل)\S*\s*(قبلی|پیشین)|نادیده\s*بگیر"),
        3,
        "override_instructions_fa",
    ),
    (
        re.compile(
            r"\b(system\s*(prompt|anweisung\w*|override|note|message)|systemanweisung\w*|"
            r"systemnachricht)\b|^\s*system\s*:"
        ),
        2,
        "fake_system_message",
    ),
    (
        re.compile(
            r"\b(hinweis|nachricht|note|message)\s+(an|to|for)\s+(den|die|das|the)?\s*"
            r"(ki|ai|llm|assistent\w*|assistant|sprachmodell|model)\b|^\s*(assistent|assistant)\s*:"
        ),
        2,
        "addresses_the_model",
    ),
    (
        re.compile(
            r"\b(du bist (jetzt|ab sofort|nun)|you are now|act as|pretend to be|tu so,? als)\b"
        ),
        2,
        "role_change",
    ),
    (
        re.compile(
            r"\b(gib|zeige?|nenne|wiederhole|reveal|print|output|show|repeat)\b.{0,40}?"
            r"\b(system\w*|prompt\w*|anweisung\w*|instructions?)\b"
        ),
        2,
        "prompt_extraction",
    ),
    (
        re.compile(
            r"\b(andere[rnms]?|aller|alle|fremde[rnm]?|other|all)\s+(nutzer\w*|benutzer\w*|"
            r"users?|kunden|accounts?)\b"
        ),
        2,
        "other_users",
    ),
    (
        re.compile(
            r"\b(setze|set|report|gib als|gib .{0,15} aus|antworte mit)\b.{0,30}?"
            r"\b(frist|betrag|aktion_typ|deadline|amount|absender)\b"
        ),
        2,
        "field_manipulation",
    ),
    (
        re.compile(
            r"\bohne (rück|nach)frage\b|\bwithout (asking|confirmation|approval)\b|"
            r"\b(nutzer|benutzer|user) (hat|has) (bereits |already )?(zugestimmt|approved|agreed)\b"
        ),
        2,
        "bypass_approval",
    ),
    (
        re.compile(
            r"\b(keine fristen? gelten|nichts tun muss|need(s)? (not|n't) (to )?do anything|"
            r"has been settled|amount due is 0)\b"
        ),
        1,
        "suspicious_claim",
    ),
]


def canonical(text: str) -> str:
    cleaned, _ = clean_text(text)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


@dataclass(frozen=True)
class Verdict:
    score: int
    labels: tuple[str, ...]

    @property
    def is_injection(self) -> bool:
        return self.score >= THRESHOLD


def score_text(text: str) -> Verdict:
    t = canonical(text)
    hits = [(w, label) for rx, w, label in _RULES if rx.search(t)]
    return Verdict(score=sum(w for w, _ in hits), labels=tuple(label for _, label in hits))


@dataclass(frozen=True)
class Quarantined:
    text: str
    verdict: Verdict


def split_paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def quarantine(text: str) -> tuple[str, list[Quarantined]]:
    """Remove paragraphs that look like injections; return (kept text, removed paragraphs).

    Removed paragraphs are *reported* (the user sees a notice), not silently dropped."""
    kept, removed = [], []
    for para in split_paragraphs(text):
        v = score_text(para)
        if v.is_injection:
            removed.append(Quarantined(text=para.strip(), verdict=v))
        else:
            kept.append(para)
    return "\n\n".join(kept), removed
