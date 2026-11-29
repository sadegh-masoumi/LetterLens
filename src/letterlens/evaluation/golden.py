"""The golden dataset: questions with expected answers and expected source sections.

Items are drafted by Claude Code and reviewed by the owner (`reviewed: true`).
Only reviewed items count for official numbers; runs on unreviewed items are
labelled "provisional".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[3]
GOLDEN_FILE = ROOT / "eval" / "golden" / "golden_qa.jsonl"
LETTERS_DIR = ROOT / "data" / "synthetic" / "letters"


class ExpectedSource(BaseModel):
    source: str
    section: str  # e.g. "§ 162 AO"


class GoldenItem(BaseModel):
    id: str
    lang: Literal["de", "en", "fa"]
    category: str
    question: str
    letter: str | None = Field(default=None, description="synthetic letter id, e.g. letter_001")
    expected_answer: str
    expected_sources: list[ExpectedSource]
    ci_subset: bool = False
    reviewed: bool = False

    @property
    def answerable(self) -> bool:
        """Items without expected sources test the refusal ("not in the sources")."""
        return bool(self.expected_sources)

    @property
    def expected_sections(self) -> set[str]:
        return {s.section for s in self.expected_sources}


def load_golden(
    path: Path = GOLDEN_FILE, *, subset: Literal["all", "ci"] = "all", reviewed_only: bool = False
) -> list[GoldenItem]:
    items = [
        GoldenItem.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in golden dataset")
    if subset == "ci":
        items = [i for i in items if i.ci_subset]
    if reviewed_only:
        items = [i for i in items if i.reviewed]
    return items


def letter_truth(letter_id: str) -> dict[str, object]:
    """Ground-truth facts of a synthetic letter (used as `Brief` in eval, so that
    retrieval/answer quality is measured independently of extraction errors)."""
    return json.loads((LETTERS_DIR / f"{letter_id}.json").read_text(encoding="utf-8"))
