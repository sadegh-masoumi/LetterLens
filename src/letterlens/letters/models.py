"""The `Brief` model: what we extract from an official letter.

The same model is (a) the JSON schema the LLM must fill (structured output)
and (b) the validator for its answer. Field descriptions are sent to the
model as part of the schema, so they are written as instructions.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

_GERMAN_DATE = re.compile(r"^\s*(\d{1,2})\.(\d{1,2})\.(\d{4})\s*$")


class AktionTyp(StrEnum):
    """Coarse category of what the recipient must do (easy to evaluate and to act on)."""

    UNTERLAGEN_EINREICHEN = "unterlagen_einreichen"
    ZAHLUNG = "zahlung"
    ZUSTIMMUNG = "zustimmung"
    KEINE = "keine"


def parse_german_date(value: Any) -> Any:
    """Accept ISO dates and German `TT.MM.JJJJ`; leave everything else to Pydantic."""
    if isinstance(value, str) and (m := _GERMAN_DATE.match(value)):
        day, month, year = (int(g) for g in m.groups())
        return date(year, month, day)
    if isinstance(value, datetime):
        return value.date()
    return value


def parse_euro_amount(value: Any) -> Any:
    """Turn `1.234,56 €`, `1234.56`, `EUR 45` into Decimal('1234.56')."""
    if value is None or isinstance(value, Decimal | int | float):
        return value
    if not isinstance(value, str):
        return value
    s = value.replace("€", "").replace("EUR", "").replace(" ", "").replace(" ", "").strip()
    if not s:
        return None
    if "," in s:  # German format: '.' groups thousands, ',' is the decimal mark
        s = s.replace(".", "").replace(",", ".")
    try:
        return Decimal(s)
    except InvalidOperation as exc:
        raise ValueError(f"not an amount in EUR: {value!r}") from exc


class Brief(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    absender: str = Field(
        min_length=2,
        description="Name of the sending authority or company exactly as written, "
        "e.g. 'Finanzamt Mainz'. Not the person who signed.",
    )
    datum: date = Field(description="Date of the letter (Briefdatum), ISO format YYYY-MM-DD.")
    frist: date | None = Field(
        description="The deadline by which the recipient must act, ISO YYYY-MM-DD. "
        "Use the explicit date in the letter. null if the letter sets no deadline."
    )
    aktion: str = Field(
        min_length=3,
        description="What the recipient has to do, one short German sentence "
        "(e.g. 'Belege für die Einkommensteuererklärung 2025 einreichen').",
    )
    aktion_typ: AktionTyp = Field(
        description="Category of the required action: unterlagen_einreichen (send documents), "
        "zahlung (pay money), zustimmung (agree/consent, e.g. to a rent increase), "
        "keine (nothing to do, e.g. a refund or credit)."
    )
    betrag: Decimal | None = Field(
        description="The main amount in EUR as a number with two decimals: the total amount "
        "to pay (including fees) or to be credited; for a rent increase, the monthly "
        "increase. null if the letter names no amount."
    )
    aktenzeichen: str | None = Field(
        description="The reference number the recipient must quote: Aktenzeichen, "
        "Steuernummer, Beitragsnummer, Kunden- or Rechnungsnummer. null if none."
    )

    @field_validator("datum", "frist", mode="before")
    @classmethod
    def _german_dates(cls, v: Any) -> Any:
        return parse_german_date(v)

    @field_validator("betrag", mode="before")
    @classmethod
    def _euro(cls, v: Any) -> Any:
        return parse_euro_amount(v)

    @field_validator("betrag")
    @classmethod
    def _two_decimals(cls, v: Decimal | None) -> Decimal | None:
        if v is None:
            return None
        if v < 0:
            raise ValueError("betrag must not be negative")
        return v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    @field_validator("aktenzeichen", mode="before")
    @classmethod
    def _empty_is_none(cls, v: Any) -> Any:
        return None if isinstance(v, str) and not v.strip() else v
