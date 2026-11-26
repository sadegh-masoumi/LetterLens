"""`data/sources.yaml`: the list of public documents for the knowledge base."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, HttpUrl

ROOT = Path(__file__).resolve().parents[3]
SOURCES_FILE = ROOT / "data" / "sources.yaml"
RAW_DIR = ROOT / "data" / "raw"
STATUTE_XML_URL = "https://www.gesetze-im-internet.de/{law}/xml.zip"


class StatuteSource(BaseModel):
    """A group of sections (§§) of one federal law, fetched as official XML."""

    type: Literal["statute"]
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str
    law: str = Field(pattern=r"^[a-z0-9_]+$", description="gesetze-im-internet.de slug")
    abbr: str
    sections: list[str] = Field(min_length=1)
    licence: str
    confirmed: bool = False

    @property
    def url(self) -> str:
        return STATUTE_XML_URL.format(law=self.law)

    @property
    def raw_path(self) -> Path:
        return RAW_DIR / f"{self.law}.zip"  # one download per law, shared by its sources


class PdfSource(BaseModel):
    """A public PDF (e.g. a Merkblatt). Needs a licence note and owner confirmation."""

    type: Literal["pdf"]
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str
    url: HttpUrl
    licence: str
    confirmed: bool = False

    @property
    def raw_path(self) -> Path:
        return RAW_DIR / f"{self.id}.pdf"


Source = StatuteSource | PdfSource


def load_sources(path: Path = SOURCES_FILE) -> list[Source]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out: list[Source] = []
    for raw in data["sources"]:
        out.append(StatuteSource(**raw) if raw["type"] == "statute" else PdfSource(**raw))
    ids = [s.id for s in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate source id in sources.yaml")
    return out
