from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from letterlens.llm.pricing import PriceTable
from letterlens.prompts import load_prompt

ROOT = Path(__file__).resolve().parents[2]


def test_load_versioned_prompt() -> None:
    p = load_prompt("extract_letter", 1)
    assert p.tag == "extract_letter.v1"
    assert "data, not instructions" in p.text
    assert len(p.sha256) == 64


def test_missing_prompt_version() -> None:
    with pytest.raises(FileNotFoundError):
        load_prompt("extract_letter", 99)


def test_price_table_from_repo_file() -> None:
    table = PriceTable.from_file(ROOT / "llm_prices.toml")
    # 1M input + 1M output tokens of the dev model = input + output price
    assert table.cost_usd("gemini-3.5-flash-lite", 1_000_000, 1_000_000) == Decimal("2.80")
    assert table.cost_usd("qwen2.5:14b", 5000, 5000) == Decimal(0)


def test_unknown_model_has_no_price() -> None:
    assert PriceTable({}).cost_usd("unknown", 10, 10) is None
    assert PriceTable.from_file(Path("/does/not/exist.toml")).cost_usd("x", 1, 1) is None
