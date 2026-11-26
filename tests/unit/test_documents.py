from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from reportlab.pdfgen.canvas import Canvas

from letterlens.ingestion import documents as docs
from letterlens.ingestion.documents import (
    dehyphenate,
    load_pdf_bytes,
    load_statute,
    normalise,
    strip_repeated_lines,
)
from letterlens.ingestion.sources import StatuteSource, load_sources

STATUTE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<dokumente>
 <norm><metadaten><jurabk>AO</jurabk><enbez>§ 161</enbez><titel>Fehlmengen</titel></metadaten>
  <textdaten><text><Content><P>Nicht gewollt.</P></Content></text></textdaten></norm>
 <norm><metadaten><jurabk>AO</jurabk><enbez>§ 162</enbez>
   <titel format="XML">Schätzung von Besteuerungsgrundlagen</titel></metadaten>
  <textdaten><text><Content>
   <P>(1) Soweit die Finanzbehörde nicht ermitteln kann, hat sie zu schätzen.</P>
   <P>(2) Insbesondere wenn <DL><DT>1.</DT><DD><LA>bisher nicht erklärt,</LA></DD>
       <DT>2.</DT><DD><LA>höher als erklärt.</LA></DD></DL></P>
  </Content></text></textdaten></norm>
</dokumente>"""


def test_normalise_nfkc_and_whitespace() -> None:
    assert normalise("Ein ﬁx   Satz\n\n\n\nNeu ") == "Ein fix Satz\n\nNeu"


def test_dehyphenate_only_lowercase_continuations() -> None:
    assert dehyphenate("Besteuerungs-\ngrundlagen") == "Besteuerungsgrundlagen"
    assert dehyphenate("Miet-\nUnd Nebenkosten") == "Miet-\nUnd Nebenkosten"


def test_strip_headers_footers_and_page_numbers() -> None:
    pages = [["Finanzamt Musterstadt", f"Text {i}", f"Seite {i} von 3"] for i in (1, 2, 3)]
    assert strip_repeated_lines(pages) == [["Text 1"], ["Text 2"], ["Text 3"]]


def test_load_statute_from_xml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "ao_1977.zip"
    with zipfile.ZipFile(raw, "w") as zf:
        zf.writestr("BJNR.xml", STATUTE_XML)
    monkeypatch.setattr("letterlens.ingestion.sources.RAW_DIR", tmp_path)
    src = StatuteSource(
        type="statute",
        id="ao_test",
        title="t",
        law="ao_1977",
        abbr="AO",
        sections=["162"],
        licence="x",
        confirmed=True,
    )
    doc = load_statute(src)
    assert [s.section for s in doc.segments] == ["§ 162 AO"]
    text = doc.segments[0].text
    assert text.startswith("§ 162 AO – Schätzung von Besteuerungsgrundlagen\n\n(1) Soweit")
    assert "1. bisher nicht erklärt, 2. höher als erklärt." in text
    assert "Fehlmengen" not in text


def test_load_statute_reports_missing_sections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "ao_1977.zip"
    with zipfile.ZipFile(raw, "w") as zf:
        zf.writestr("BJNR.xml", STATUTE_XML)
    monkeypatch.setattr("letterlens.ingestion.sources.RAW_DIR", tmp_path)
    src = StatuteSource(
        type="statute",
        id="ao_test",
        title="t",
        law="ao_1977",
        abbr="AO",
        sections=["162", "999"],
        licence="x",
        confirmed=True,
    )
    with pytest.raises(ValueError, match="999"):
        load_statute(src)


def test_load_pdf_keeps_pages_and_headings_drops_footers() -> None:
    buf = io.BytesIO()
    c = Canvas(buf, invariant=1)
    for page in (1, 2, 3):
        c.drawString(72, 800, "Merkblatt Musteramt")
        c.drawString(72, 700, "§ 3 Fristen" if page == 2 else f"Absatz auf Seite {page}.")
        c.drawString(72, 680, "Die Frist beträgt einen Monat." if page == 2 else "Mehr Text.")
        c.drawString(72, 40, f"Seite {page} von 3")
        c.showPage()
    c.save()
    doc = load_pdf_bytes(buf.getvalue(), source="mb", title="Merkblatt", owner="public")
    texts = [s.text for s in doc.segments]
    assert not any("Merkblatt Musteramt" in t or "Seite 1 von 3" in t for t in texts)
    frist = next(s for s in doc.segments if "einen Monat" in s.text)
    assert frist.page == 2 and frist.section == "§ 3 Fristen"


def test_repo_sources_file_is_valid() -> None:
    sources = load_sources()
    assert len(sources) >= 15
    assert all(s.confirmed for s in sources if s.type == "statute")
    assert docs  # module imported
