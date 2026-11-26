from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from letterlens.letters.models import Brief
from tests.fakes import REFERENCE_BRIEF


def brief(**changes: Any) -> Brief:
    return Brief.model_validate({**REFERENCE_BRIEF, **changes})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-12-15", date(2026, 12, 15)),
        ("15.12.2026", date(2026, 12, 15)),
        ("1.2.2027", date(2027, 2, 1)),
    ],
)
def test_frist_accepts_iso_and_german_dates(raw: str, expected: date) -> None:
    assert brief(frist=raw).frist == expected


def test_frist_may_be_null_but_must_be_present() -> None:
    assert brief(frist=None).frist is None
    data = {k: v for k, v in REFERENCE_BRIEF.items() if k != "frist"}
    with pytest.raises(ValidationError):
        Brief.model_validate(data)


def test_frist_rejects_non_dates() -> None:
    with pytest.raises(ValidationError):
        brief(frist="next Friday")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.234,56 €", Decimal("1234.56")),
        ("45,5", Decimal("45.50")),
        (12.3, Decimal("12.30")),
        ("EUR 1234.56", Decimal("1234.56")),
        ("1234", Decimal("1234.00")),
    ],
)
def test_betrag_parses_german_amounts(raw: Any, expected: Decimal) -> None:
    assert brief(betrag=raw).betrag == expected


@pytest.mark.parametrize("raw", ["-5,00", "zwölf Euro"])
def test_betrag_rejects_negative_and_garbage(raw: str) -> None:
    with pytest.raises(ValidationError):
        brief(betrag=raw)


def test_empty_aktenzeichen_becomes_null() -> None:
    assert brief(aktenzeichen="  ").aktenzeichen is None


def test_unknown_aktion_typ_rejected() -> None:
    with pytest.raises(ValidationError):
        brief(aktion_typ="ignorieren")


def test_schema_describes_fields_for_the_llm() -> None:
    props = Brief.model_json_schema()["properties"]
    assert "deadline" in props["frist"]["description"]
    assert set(Brief.model_json_schema()["required"]) >= {"frist", "betrag", "aktenzeichen"}
