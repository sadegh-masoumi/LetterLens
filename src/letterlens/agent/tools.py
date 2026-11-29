"""Deterministic tools the agent can use (no LLM inside).

* `compute_deadline` - date arithmetic with German rules: a deadline that ends
  on a Saturday, Sunday or public holiday moves to the next working day
  (§ 108 Abs. 3 AO for tax deadlines, § 193 BGB for civil-law deadlines).
* `write_reminder_ics` / `write_reply_draft` - side effects. They write files
  to `outbox/<user>/` and are only ever called by the graph *after* human
  approval; the LLM can propose them, never execute them.
* `resolve_letter` - "the letter from yesterday" -> a concrete letter of the user.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

import holidays
from pydantic import BaseModel, Field

Unit = Literal["days", "weeks", "months"]


class DeadlineResult(BaseModel):
    start: date
    raw_end: date = Field(description="start + duration, before weekend/holiday adjustment")
    deadline: date
    moved: bool
    reason: str


def _add_months(d: date, months: int) -> date:
    m = d.month - 1 + months
    y, m = d.year + m // 12, m % 12 + 1
    # § 188 Abs. 3 BGB: if the day does not exist (31.01. + 1 month), the last day of the month.
    last = (date(y + (m // 12), m % 12 + 1, 1) - timedelta(days=1)).day
    return date(y, m, min(d.day, last))


def compute_deadline(
    start: date, amount: int, unit: Unit = "days", *, state: str = "RP"
) -> DeadlineResult:
    """Deadline `amount` days/weeks/months after `start`, moved to the next working day
    if it ends on a Saturday, Sunday or a public holiday in `state`."""
    if amount < 0:
        raise ValueError("amount must be >= 0")
    if unit == "days":
        raw = start + timedelta(days=amount)
    elif unit == "weeks":
        raw = start + timedelta(weeks=amount)
    else:
        raw = _add_months(start, amount)
    feiertage = holidays.country_holidays("DE", subdiv=state, years=range(raw.year, raw.year + 2))
    end, reasons = raw, []
    while end.weekday() >= 5 or end in feiertage:
        reasons.append(
            f"{end.isoformat()} ist {'ein ' + feiertage[end] if end in feiertage else 'Wochenende'}"
        )
        end += timedelta(days=1)
    reason = (
        "; ".join(reasons) + " -> nächster Werktag (§ 108 Abs. 3 AO / § 193 BGB)"
        if reasons
        else "Fristende ist ein Werktag"
    )
    return DeadlineResult(start=start, raw_end=raw, deadline=end, moved=bool(reasons),
                          reason=reason)  # fmt: skip


# --------------------------------------------------------------------------
# Side-effect tools (only after approval)
# --------------------------------------------------------------------------

_SAFE = re.compile(r"[^a-z0-9_-]")


def _user_dir(outbox: Path, user_id: str) -> Path:
    d = outbox / _SAFE.sub("_", user_id.lower())
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ics_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def write_reminder_ics(
    outbox: Path, user_id: str, *, on: date, title: str, description: str
) -> Path:
    """An all-day calendar entry (RFC 5545) with an alarm at 09:00 that day."""
    uid = f"{uuid.uuid4()}@letterlens"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//LetterLens//Reminder//DE",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        f"DTSTAMP:{stamp}",
        f"DTSTART;VALUE=DATE:{on.strftime('%Y%m%d')}",
        f"DTEND;VALUE=DATE:{(on + timedelta(days=1)).strftime('%Y%m%d')}",
        f"SUMMARY:{_ics_escape(title)}",
        f"DESCRIPTION:{_ics_escape(description)}",
        "BEGIN:VALARM",
        "ACTION:DISPLAY",
        f"DESCRIPTION:{_ics_escape(title)}",
        "TRIGGER;RELATED=START:PT9H",
        "END:VALARM",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    path = _user_dir(outbox, user_id) / f"reminder_{on.isoformat()}_{uid[:8]}.ics"
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")  # RFC 5545: CRLF
    return path


def write_reply_draft(outbox: Path, user_id: str, *, subject: str, body_markdown: str) -> Path:
    slug = _SAFE.sub("-", subject.lower())[:40].strip("-") or "antwort"
    path = _user_dir(outbox, user_id) / f"draft_{date.today().isoformat()}_{slug}.md"
    header = (
        "<!-- Entwurf von LetterLens - bitte prüfen, ergänzen und selbst versenden. "
        "Keine Rechts- oder Steuerberatung. -->\n\n"
    )
    path.write_text(f"{header}# {subject}\n\n{body_markdown.strip()}\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# Memory: which letter does the user mean?
# --------------------------------------------------------------------------

_RELATIVE_DAYS = {
    0: ("heute", "today", "امروز"),
    1: ("gestern", "yesterday", "دیروز"),
    2: ("vorgestern", "day before yesterday", "پریروز"),
}


@dataclass(frozen=True)
class LetterRef:
    id: str
    filename: str
    absender: str
    created: date


def resolve_letter(message: str, letters: list[LetterRef], *, today: date) -> LetterRef | None:
    """Pick the letter a message refers to by relative day ("gestern", "yesterday",
    "دیروز"), else by sender name, else the most recent one. `letters` are the
    caller's own letters only (the store filters by owner)."""
    if not letters:
        return None
    text = message.lower()
    for days_ago in (2, 1, 0):  # "vorgestern" contains "gestern": check longest first
        if any(w in text for w in _RELATIVE_DAYS[days_ago]):
            target = today - timedelta(days=days_ago)
            same_day = [lt for lt in letters if lt.created == target]
            if same_day:
                return max(same_day, key=lambda lt: lt.created)
    for lt in letters:
        name = lt.absender.lower()
        if name and (name in text or name.split()[0] in text.split()):
            return lt
    return max(letters, key=lambda lt: lt.created)
