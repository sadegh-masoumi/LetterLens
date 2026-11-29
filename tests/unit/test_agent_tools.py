from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from letterlens.agent.graph import previous_working_day, render_answer
from letterlens.agent.tools import (
    LetterRef,
    compute_deadline,
    resolve_letter,
    write_reminder_ics,
    write_reply_draft,
)


def test_deadline_on_working_day_is_unchanged() -> None:
    r = compute_deadline(date(2026, 11, 17), 28)  # -> Tue 15.12.2026
    assert r.deadline == date(2026, 12, 15) and not r.moved


def test_deadline_moves_over_weekend_and_christmas() -> None:
    r = compute_deadline(date(2026, 11, 25), 30)  # -> Fri 25.12.2026 (holiday), Sat, Sun
    assert r.raw_end == date(2026, 12, 25)
    assert r.deadline == date(2026, 12, 28) and r.moved
    assert "Weihnacht" in r.reason and "§ 108" in r.reason


def test_month_deadline_uses_last_day_of_shorter_month() -> None:
    assert compute_deadline(date(2027, 1, 31), 1, "months").raw_end == date(2027, 2, 28)


def test_negative_amount_rejected() -> None:
    with pytest.raises(ValueError):
        compute_deadline(date(2026, 1, 1), -1)


def test_reminder_falls_back_to_previous_working_day() -> None:
    assert previous_working_day(date(2026, 12, 13), "RP") == date(2026, 12, 11)  # Sun -> Fri
    assert previous_working_day(date(2026, 12, 10), "RP") == date(2026, 12, 10)


def test_ics_is_valid_rfc5545_and_escaped(tmp_path: Path) -> None:
    p = write_reminder_ics(
        tmp_path,
        "Alice",
        on=date(2026, 12, 10),
        title="Frist; Finanzamt",
        description="Belege, bitte",
    )
    text = p.read_bytes().decode("utf-8")  # read_text() would normalise CRLF away
    assert p.parent.name == "alice" and p.suffix == ".ics"
    assert text.startswith("BEGIN:VCALENDAR\r\n") and text.endswith("END:VCALENDAR\r\n")
    assert "DTSTART;VALUE=DATE:20261210" in text
    assert "SUMMARY:Frist\\; Finanzamt" in text and "DESCRIPTION:Belege\\, bitte" in text


def test_reply_draft_written_with_disclaimer(tmp_path: Path) -> None:
    p = write_reply_draft(tmp_path, "bob", subject="Einspruch Bescheid 2025", body_markdown="Text")
    assert p.name.endswith("einspruch-bescheid-2025.md")
    assert "Keine Rechts- oder Steuerberatung" in p.read_text()


def test_user_dir_cannot_escape_outbox(tmp_path: Path) -> None:
    p = write_reply_draft(tmp_path, "../../etc", subject="x", body_markdown="y")
    assert tmp_path in p.parents


LETTERS = [
    LetterRef("1", "a.pdf", "Finanzamt Mainz", date(2026, 11, 26)),
    LetterRef("2", "b.pdf", "Hausverwaltung Müller GmbH", date(2026, 11, 27)),
    LetterRef("3", "c.pdf", "Stadtwerke", date(2026, 11, 25)),
]


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Was bedeutet der Brief von gestern?", "1"),
        ("What about yesterday's letter?", "1"),
        ("نامه دیروز چه می‌گوید؟", "1"),
        ("Und der Brief von vorgestern?", "3"),
        ("Was will die Hausverwaltung von mir?", "2"),
        ("Was steht im Brief?", "2"),  # default: most recent
    ],
)
def test_resolve_letter(message: str, expected: str) -> None:
    ref = resolve_letter(message, LETTERS, today=date(2026, 11, 27))
    assert ref is not None and ref.id == expected


def test_render_answer_drops_unknown_chunk_ids() -> None:
    retrieved = [{"chunk_id": 7, "source": "ao_schaetzung", "section": "§ 162 AO", "page": None}]
    text, cites, invalid = render_answer({"answer": "Schätzung [#7]. Erfunden [#99]."}, retrieved)
    assert text == "Schätzung [ao_schaetzung, § 162 AO]. Erfunden."
    assert [c["chunk_id"] for c in cites] == [7] and invalid == [99]
