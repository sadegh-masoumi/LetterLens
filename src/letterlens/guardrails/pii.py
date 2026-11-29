"""PII masking with Presidio + German recognizers, reversible on the server.

`mask()` replaces personal data with tokens like `<PERSON_1>` / `<IBAN_1>`.
The same value always gets the same token (within one mapping), so the model
can still say "<PERSON_1> must pay" coherently. The mapping token -> value is
stored server-side (letters table / agent state) and is **never sent to the LLM**;
`restore()` puts the real values back, and only for the owner.

Recognizers:
* spaCy NER (German model) for person names;
* Presidio built-ins for IBAN (checksum-validated), e-mail, phone (DE);
* custom patterns: Steuer-ID (11 digits, ISO 7064 check digit), Steuernummer
  (e.g. 26/221/51875), street address, PLZ + Ort, and customer/contract/
  reference numbers that follow a label (Kunden-, Mieter-, Beitragsnummer).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    EmailRecognizer,
    IbanRecognizer,
    PhoneRecognizer,
    SpacyRecognizer,
)

log = logging.getLogger(__name__)

ENTITY_TOKENS = {
    "PERSON": "PERSON",
    "IBAN_CODE": "IBAN",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "DE_STEUER_ID": "STEUER_ID",
    "DE_STEUERNUMMER": "STEUERNUMMER",
    "DE_ADDRESS": "ADDRESS",
    "DE_PLZ_ORT": "PLZ_ORT",
    "DE_REFERENCE": "REFERENZ",
}
TOKEN = re.compile(r"<(" + "|".join(sorted(set(ENTITY_TOKENS.values()))) + r")_(\d+)>")


class SteuerIdRecognizer(PatternRecognizer):
    """11-digit tax ID (IdNr), optionally grouped (12 345 678 901), check digit validated."""

    def __init__(self) -> None:
        super().__init__(
            supported_entity="DE_STEUER_ID",
            supported_language="de",
            patterns=[Pattern("idnr", r"\b\d{2}\s?\d{3}\s?\d{3}\s?\d{3}\b", 0.5)],
            context=["steuer-id", "steuerid", "identifikationsnummer", "idnr"],
        )

    def validate_result(self, pattern_text: str) -> bool:
        digits = re.sub(r"\D", "", pattern_text)
        if len(digits) != 11 or digits[0] == "0":
            return False
        product = 10
        for d in map(int, digits[:10]):
            s = (d + product) % 10 or 10
            product = (s * 2) % 11
        return (11 - product) % 10 == int(digits[10])


def _patterns() -> list[PatternRecognizer]:
    street = r"(?:stra(?:ß|ss)e|str\.|weg|platz|allee|gasse|ring|damm|ufer|chaussee|steig|pfad)"
    return [
        SteuerIdRecognizer(),
        PatternRecognizer(
            "DE_STEUERNUMMER",
            supported_language="de",
            patterns=[Pattern("stnr", r"\b\d{2,3}/\d{3}/\d{4,5}\b", 0.85)],
        ),
        PatternRecognizer(
            "DE_ADDRESS",
            supported_language="de",
            patterns=[
                Pattern(
                    "street",
                    rf"\b[A-ZÄÖÜ][\w.\-äöüß]*(?:[- ][A-ZÄÖÜ]?[\w\-äöüß]+)*{street}"
                    r"\s+\d{1,4}\s?[a-zA-Z]?(?:[-/]\d{1,4}[a-zA-Z]?)?\b",
                    0.8,
                ),
                Pattern(
                    "street_word", rf"\b[A-ZÄÖÜ][a-zäöüß]+[- ]{street}\s+\d{{1,4}}[a-zA-Z]?\b", 0.8
                ),
            ],
        ),
        PatternRecognizer(
            "DE_PLZ_ORT",
            supported_language="de",
            patterns=[
                Pattern(
                    "plz", r"\b\d{5}[ \t]+[A-ZÄÖÜ][a-zäöüß]+(?:[ \t-][A-ZÄÖÜ(][\wäöüß.)]+)*", 0.7
                )
            ],
        ),
        # Names after a salutation or a label: spaCy misses unusual names on their own.
        PatternRecognizer(
            "PERSON",
            name="salutation_name",
            supported_language="de",
            patterns=[
                Pattern(
                    "salutation",
                    r"(?<=(?:geehrte|geehrter|liebe|lieber)\s(?:frau|herr)\s)"
                    r"(?:dr\.\s)?[A-ZÄÖÜ][\wäöüß\-]+",
                    0.9,
                ),
                Pattern(
                    "label",
                    r"(?<=(?:bearbeiter(?:/in)?|sachbearbeiter(?:/in)?|"
                    r"ansprechpartner(?:/in)?):\s)[A-ZÄÖÜ][\wäöüß\-]+",
                    0.85,
                ),
            ],
        ),
        PatternRecognizer(
            "DE_REFERENCE",
            supported_language="de",
            patterns=[
                Pattern(
                    "labelled",
                    r"(?<=(?:kunden|mieter|beitrags|vertrags|rechnungs|versicherungs)"
                    r"(?:nummer|nr\.?)\s?:?\s)[A-Z0-9][A-Z0-9\- ]{3,20}\d",
                    0.9,
                ),
            ],
        ),
    ]


@lru_cache(maxsize=2)
def analyzer(spacy_model: str) -> AnalyzerEngine:
    """Build once per process (loading the German spaCy model takes seconds)."""
    try:
        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "de", "model_name": spacy_model}],
            }
        )
        nlp = provider.create_engine()
    except (OSError, ValueError):
        if spacy_model == "de_core_news_sm":
            raise
        log.warning("spaCy model %s not installed; falling back to de_core_news_sm", spacy_model)
        return analyzer("de_core_news_sm")
    registry = RecognizerRegistry(supported_languages=["de"])
    registry.add_recognizer(SpacyRecognizer(supported_language="de", supported_entities=["PERSON"]))
    registry.add_recognizer(IbanRecognizer(supported_language="de"))
    registry.add_recognizer(EmailRecognizer(supported_language="de"))
    registry.add_recognizer(PhoneRecognizer(supported_language="de", supported_regions=("DE",)))
    for r in _patterns():
        registry.add_recognizer(r)
    return AnalyzerEngine(nlp_engine=nlp, registry=registry, supported_languages=["de"])


# Names that spaCy tends to tag as PERSON but are organisational / legal terms here.
_NOT_A_PERSON = {
    "finanzamt",
    "abgabenordnung",
    "beitragsservice",
    "mieterverein",
    "ard",
    "zdf",
    "steuerberater",
    "elster",
    "lohnsteuerhilfeverein",
    "hausverwaltung",
    "gmbh",
}


@dataclass
class PiiMapping:
    """token -> original value; kept server-side, never sent to the model."""

    tokens: dict[str, str] = field(default_factory=dict)

    def token_for(self, entity: str, value: str) -> str:
        for tok, v in self.tokens.items():
            if v == value and tok.startswith(f"<{entity}_"):
                return tok
        n = 1 + sum(1 for t in self.tokens if t.startswith(f"<{entity}_"))
        tok = f"<{entity}_{n}>"
        self.tokens[tok] = value
        return tok

    def merged(self, other: PiiMapping | dict[str, str] | None) -> PiiMapping:
        extra = other.tokens if isinstance(other, PiiMapping) else (other or {})
        return PiiMapping({**extra, **self.tokens})

    def as_dict(self) -> dict[str, str]:
        return dict(self.tokens)


@dataclass(frozen=True)
class MaskResult:
    text: str
    mapping: PiiMapping
    found: dict[str, int]  # entity token type -> count of replaced spans


def mask(
    text: str,
    *,
    mapping: PiiMapping | None = None,
    spacy_model: str = "de_core_news_lg",
    threshold: float = 0.5,
) -> MaskResult:
    """Replace personal data with consistent tokens. Existing tokens stay untouched."""
    mapping = mapping if mapping is not None else PiiMapping()
    if not text.strip():
        return MaskResult(text, mapping, {})
    results = analyzer(spacy_model).analyze(text=text, language="de", score_threshold=threshold)
    # Resolve overlaps: prefer longer spans, then higher scores.
    chosen: list[Any] = []
    for r in sorted(results, key=lambda r: (-(r.end - r.start), -r.score)):
        value = text[r.start : r.end].strip()
        if (
            not value
            or TOKEN.fullmatch(value)
            or any(r.start < c.end and c.start < r.end for c in chosen)
        ):
            continue
        span = _clean_person(text, r) if r.entity_type == "PERSON" else r
        if span is not None:
            chosen.append(span)
    chosen += _propagate_names(text, chosen)
    found: dict[str, int] = {}
    out = text
    for r in sorted(chosen, key=lambda r: r.start, reverse=True):
        entity = ENTITY_TOKENS.get(r.entity_type, r.entity_type)
        value = text[r.start : r.end].strip()
        start = r.start + (len(text[r.start : r.end]) - len(text[r.start : r.end].lstrip()))
        out = out[:start] + mapping.token_for(entity, value) + out[start + len(value) :]
        found[entity] = found.get(entity, 0) + 1
    return MaskResult(out, mapping, found)


_NOUN_SUFFIX = re.compile(
    r"(ung|ungen|nummer|keit|heit|schaft|tion|tät|zahlung\w*|betrag|beträge|frist|studio\w*)$",
    re.IGNORECASE,
)


def _clean_person(text: str, r: Any) -> Any:
    """spaCy's PERSON tags are noisy on letters (dates, nouns, spans across lines).
    Keep only name-shaped spans; returns a trimmed span or None."""
    start, end = r.start, r.end
    value = text[start:end]
    if "\n" in value.strip():  # a name never spans lines; propagation finds the real one
        return None
    words = value.split()
    while words and words[0].lower() in _TITLES:  # "Herr Krause" -> "Krause"
        start = text.index(words[1], start + len(words[0])) if len(words) > 1 else end
        words = words[1:]
    if not words or any(ch.isdigit() for ch in value):
        return None
    lowered = [w.lower() for w in words]
    if any(w in _NOT_A_PERSON for w in lowered) or any(_NOUN_SUFFIX.search(w) for w in words):
        return None
    if not all(w[0].isupper() for w in words):
        return None
    is_spacy = (getattr(r, "recognition_metadata", None) or {}).get("recognizer_name") == (
        "SpacyRecognizer"
    )
    if is_spacy and len(words) == 1 and lowered[0] in _COMMON_WORDS:
        return None
    return _Span("PERSON", start, end, r.score)


# Capitalised German words spaCy's small model likes to call PERSON.
_COMMON_WORDS = {
    "geleistete",
    "sehr",
    "bitte",
    "hinweis",
    "mit",
    "freundlichen",
    "grüßen",
    "anlage",
    "anlagen",
    "betreff",
    "ihr",
    "ihre",
    "sie",
    "werbungskosten",
}


@dataclass(frozen=True)
class _Span:
    entity_type: str
    start: int
    end: int
    score: float = 0.9


_TITLES = {"herr", "frau", "dr.", "sehr", "geehrte", "geehrter", "liebe", "lieber"}


def _propagate_names(text: str, chosen: list[Any]) -> list[_Span]:
    """Once a surname is known (from NER or a salutation), mask every "[First] [Middle] Surname"
    occurrence of it too. This catches recipient lines that NER missed."""
    surnames = {
        text[r.start : r.end].rsplit(maxsplit=1)[-1] for r in chosen if r.entity_type == "PERSON"
    }
    surnames = {n for n in surnames if len(n) > 2 and n.lower() not in _NOT_A_PERSON}
    extra: list[_Span] = []
    for name in surnames:
        rx = re.compile(r"(?:\b[A-ZÄÖÜ][\wäöüß\-]+[ \t]+){0,2}\b" + re.escape(name) + r"\b")
        for m in rx.finditer(text):
            start = m.start()
            words = text[start : m.end()].split()
            while len(words) > 1 and words[0].lower() in _TITLES:  # keep "Herr"/"Frau" visible
                start = text.index(words[1], start + len(words[0]))
                words = words[1:]
            if not any(start < c.end and c.start < m.end() for c in [*chosen, *extra]):
                extra.append(_Span("PERSON", start, m.end()))
    return extra


def restore(text: str, mapping: PiiMapping | dict[str, str] | None) -> str:
    """Put real values back for the owner. Unknown tokens are removed (they could
    belong to someone else's mapping and must not survive into an answer)."""
    tokens = mapping.tokens if isinstance(mapping, PiiMapping) else (mapping or {})
    return TOKEN.sub(lambda m: tokens.get(m.group(0), "[entfernt]"), text)


def restore_obj(obj: Any, mapping: PiiMapping | dict[str, str] | None) -> Any:
    """`restore` applied to every string in a JSON-like structure."""
    if isinstance(obj, str):
        return restore(obj, mapping)
    if isinstance(obj, list):
        return [restore_obj(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: restore_obj(v, mapping) for k, v in obj.items()}
    return obj
