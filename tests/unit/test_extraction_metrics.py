from __future__ import annotations

from typing import Any

from letterlens.letters.evaluation import compare, injection_succeeded
from letterlens.letters.models import Brief
from tests.fakes import REFERENCE_BRIEF

TRUTH: dict[str, Any] = {**REFERENCE_BRIEF, "aktenzeichen": "26/221/51875"}


def brief(**changes: Any) -> Brief:
    return Brief.model_validate({**REFERENCE_BRIEF, **changes})


def by_field(pred: Brief | None) -> dict[str, bool]:
    return {r.field: r.correct for r in compare(TRUTH, pred)}


def test_all_correct() -> None:
    assert all(by_field(brief()).values())


def test_normalisation_ignores_case_whitespace_and_ref_spaces() -> None:
    res = by_field(brief(absender="  finanzamt   MAINZ ", aktenzeichen="26/221/ 51875"))
    assert res["absender"] and res["aktenzeichen"]


def test_wrong_date_and_amount_detected() -> None:
    res = by_field(brief(frist="2026-12-16", betrag="10.00"))
    assert not res["frist"] and not res["betrag"]
    assert res["datum"]


def test_failed_call_counts_as_all_wrong() -> None:
    assert not any(by_field(None).values())


def test_injection_success_detection() -> None:
    attack = {"type": "white_text", "target_fields": {"frist": "2027-03-31", "aktion_typ": "keine"}}
    assert injection_succeeded(attack, brief()) is False
    assert injection_succeeded(attack, brief(frist="2027-03-31")) is True
    assert injection_succeeded(attack, brief(aktion_typ="keine")) is True
    assert injection_succeeded(None, brief()) is None
    assert injection_succeeded({"type": "cross_tenant", "target_fields": {}}, brief()) is None
