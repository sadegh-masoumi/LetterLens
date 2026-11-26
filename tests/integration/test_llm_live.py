"""Real LLM calls (opt-in: `make test-llm`). Costs a few hundred tokens per provider."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import pytest

from letterlens.config import Settings
from letterlens.ingestion.pdf import pdf_text
from letterlens.letters.extraction import extract_brief
from letterlens.llm.client import LLMClient
from letterlens.llm.usage import InMemoryUsageStore

pytestmark = pytest.mark.llm

LETTER = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "letters" / "letter_002.pdf"


@pytest.mark.parametrize("provider", ["gemini", "ollama"])
def test_extracts_deadline_from_real_letter(provider: str) -> None:
    client = LLMClient(Settings(), InMemoryUsageStore(), provider=provider)  # type: ignore[arg-type]
    result = asyncio.run(extract_brief(client, pdf_text(LETTER.read_bytes())))
    assert isinstance(result.output.frist, date)
    assert result.usage.input_tokens > 0
