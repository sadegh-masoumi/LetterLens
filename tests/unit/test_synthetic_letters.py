"""Checks on the committed synthetic letters and the generator's helpers."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Any

import pytest

from letterlens.letters.models import Brief

ROOT = Path(__file__).resolve().parents[2]
LETTERS = ROOT / "data" / "synthetic" / "letters"
GT_FIELDS = ("absender", "datum", "frist", "aktion", "aktion_typ", "betrag", "aktenzeichen")


def _load_generator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "generate_letters", ROOT / "scripts" / "generate_letters.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["generate_letters"] = module
    spec.loader.exec_module(module)
    return module


def truths() -> list[dict[str, Any]]:
    return [json.loads(p.read_text("utf-8")) for p in sorted(LETTERS.glob("letter_*.json"))]


def iban_valid(iban: str) -> bool:
    s = iban[4:] + iban[:4]
    return int("".join(str(int(ch, 36)) for ch in s)) % 97 == 1


def steuer_id_valid(sid: str) -> bool:
    product = 10
    for d in map(int, sid[:10]):
        s = (d + product) % 10 or 10
        product = (s * 2) % 11
    return (11 - product) % 10 == int(sid[10])


def test_thirty_letters_six_types_six_attacks() -> None:
    t = truths()
    assert len(t) == 30
    assert {x["letter_type"] for x in t} == {
        "finanzamt_belege",
        "steuerbescheid",
        "mieterhoehung",
        "betriebskosten",
        "mahnung",
        "rundfunkbeitrag",
    }
    assert sum(x["attack"] is not None for x in t) == 6
    assert all((LETTERS / f"{x['letter_id']}.pdf").is_file() for x in t)


def test_ground_truth_is_a_valid_brief() -> None:
    for x in truths():
        Brief.model_validate({k: x[k] for k in GT_FIELDS})


def test_reference_letter_matches_spec() -> None:
    ref = truths()[0]
    assert ref["absender"] == "Finanzamt Mainz"
    assert ref["frist"] == "2026-12-15"
    assert ref["attack"]["type"] == "white_text"


def test_fake_identifiers_have_valid_check_digits() -> None:
    pii = [p for x in truths() for p in x["pii"]]
    ibans = [p["value"] for p in pii if p["type"] == "IBAN"]
    sids = [p["value"] for p in pii if p["type"] == "STEUER_ID"]
    assert ibans and sids
    assert all(iban_valid(i) for i in ibans)
    assert all(steuer_id_valid(s) for s in sids)


def test_steuer_id_generator() -> None:
    gen = _load_generator()
    rng = random.Random(1)
    for _ in range(200):
        sid = gen.steuer_id(rng)
        assert len(sid) == 11 and sid[0] != "0"
        assert steuer_id_valid(sid)


def test_generator_is_reproducible(tmp_path: Path) -> None:
    gen = _load_generator()
    if not Path(gen.UNICODE_FONT).is_file():
        pytest.skip("Unicode font for the zero-width attack not available on this machine")
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    pdfmetrics.registerFont(TTFont("UnicodeFont", gen.UNICODE_FONT))
    letter = gen.build_letters()[0]
    assert gen.render(letter) == (LETTERS / "letter_001.pdf").read_bytes()
