"""The LetterLens agent as an explicit LangGraph graph.

    guard_input -> understand_letter -> agent -> [propose_action -> human_approval
                -> execute_action] -> compose_answer -> guard_output

Design:
* **Tool loop inside one node.** The `agent` node is a Pydantic AI agent that
  may call `search_knowledge` / `get_document_section` (through an MCP client)
  and `compute_deadline` several times before it returns an `AgentDecision`.
  That loop is the LLM's business; the *business process* (approval, side
  effects) is explicit graph structure, not LLM free will.
* **Least privilege.** Side-effect tools are not given to the LLM at all. It can
  only *propose* an action (`proposed_action`); `human_approval` pauses the graph
  with `interrupt()`, and only `execute_action` - after a human said yes - writes
  files.
* **Durable.** State is plain JSON and checkpointed in Postgres after every node,
  so a pending approval survives an API restart; resuming continues at
  `human_approval` with `Command(resume=...)`.
* **Guardrails (Phase 5).** `guard_input` sanitises and PII-masks the message and
  refuses injection attempts before any LLM call. Everything in the state is
  masked; real values are restored only at the API boundary, for the owner.
  `execute_action` enforces the daily action limit and writes the real values
  into the user's files. `guard_output` re-checks cited chunks against the DB and
  strips claims of side effects that did not happen.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, TypedDict

import holidays
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from pydantic_ai import AbstractToolset, FunctionToolset, ModelRetry, ToolCallPart, ToolReturnPart

from letterlens.agent.tools import (
    LetterRef,
    compute_deadline,
    resolve_letter,
    write_reminder_ics,
    write_reply_draft,
)
from letterlens.config import Settings
from letterlens.generation.answer import facts_block
from letterlens.guardrails.output import scrub_action_claims, ungrounded_sentences
from letterlens.guardrails.pii import restore
from letterlens.guardrails.pipeline import BLOCKED_ANSWER, check_message
from letterlens.letters.models import Brief
from letterlens.letters.store import LetterStore
from letterlens.llm.client import LLMClient
from letterlens.observability.tracing import tracing
from letterlens.prompts import load_prompt
from letterlens.security.audit import AuditEvent, AuditLog
from letterlens.security.vault import PiiVault

log = logging.getLogger(__name__)

AGENT_PROMPT = ("agent", 1)
KNOWLEDGE_TOOLS = ("search_knowledge", "get_document_section")
_MARKER = re.compile(r"\[#\s*(\d+(?:\s*,\s*#?\s*\d+)*)\]")
_LETTER_WORDS = ("brief", "schreiben", "bescheid", "mahnung", "letter", "notice", "نامه", "برگه")


# --------------------------------------------------------------------------
# Structured LLM output
# --------------------------------------------------------------------------


class ProposedAction(BaseModel):
    type: Literal["create_reminder", "draft_reply"]
    reason: str = Field(description="One sentence: why this action helps the user.")
    reminder_date: date | None = Field(
        default=None, description="Only if the user asked for a specific day; else null."
    )
    reminder_title: str | None = None
    reply_subject: str | None = None
    reply_body_markdown: str | None = None


class AgentDecision(BaseModel):
    answer: str = Field(description="Answer with [#chunk_id] citations after statements.")
    answerable: bool = Field(description="False if the retrieved passages do not cover it.")
    language: Literal["de", "en", "fa", "other"] = Field(description="Language of the user.")
    proposed_action: ProposedAction | None = None


# --------------------------------------------------------------------------
# State (JSON only: it is checkpointed in Postgres)
# --------------------------------------------------------------------------


class AgentState(TypedDict, total=False):
    user_id: str
    message: str
    letter_id: str | None
    letter: dict[str, Any] | None  # Brief as JSON
    history: list[dict[str, str]]  # [{"role": "user"|"assistant", "content": ...}]
    retrieved: list[dict[str, Any]]  # passages returned by knowledge tools this turn
    draft: dict[str, Any] | None  # AgentDecision as JSON
    pending_action: dict[str, Any] | None
    approval: dict[str, Any] | None  # {"approved": bool, "comment": str | None}
    action_result: dict[str, Any] | None
    answer: str | None
    citations: list[dict[str, Any]]
    notes: list[str]
    blocked: bool  # the input guardrail refused this turn
    security_notices: list[str]  # shown to the user
    guardrails: dict[str, Any]  # decisions, for the audit log
    tools_called: list[str]


def turn_input(user_id: str, message: str, letter_id: str | None = None) -> dict[str, Any]:
    """Input for a new user turn: resets everything that belongs to the previous turn."""
    return {
        "user_id": user_id,
        "message": message,
        "letter_id": letter_id,
        "retrieved": [],
        "draft": None,
        "pending_action": None,
        "approval": None,
        "action_result": None,
        "answer": None,
        "citations": [],
        "notes": [],
        "blocked": False,
        "security_notices": [],
        "guardrails": {},
        "tools_called": [],
    }


@dataclass
class AgentDeps:
    llm: LLMClient
    letters: LetterStore
    toolset_for: Callable[[str], AbstractToolset[Any]]  # user id -> MCP knowledge toolset
    settings: Settings
    today: Callable[[], date] = field(default=date.today)
    vault: PiiVault | None = None
    audit: AuditLog | None = None
    # (chunk ids, user) -> {chunk id: owner} for chunks the user may see (DB re-check)
    visible_owners: Callable[[list[int], str], dict[int, str]] | None = None


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _label(p: dict[str, Any]) -> str:
    parts = [str(p.get("source"))]
    if p.get("page") is not None:
        parts.append(f"S. {p['page']}")
    if p.get("section"):
        parts.append(str(p["section"]))
    return "[" + ", ".join(parts) + "]"


def _as_dict(content: Any) -> Any:
    if hasattr(content, "model_dump"):
        return content.model_dump(mode="json")
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return None
    return content


def passages_from_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """Collect the passages that knowledge tools actually returned in this run.

    Only these may be cited: the model cannot cite a chunk it never saw."""
    found: dict[int, dict[str, Any]] = {}
    for msg in messages:
        for part in getattr(msg, "parts", []):
            if not isinstance(part, ToolReturnPart) or part.tool_name not in KNOWLEDGE_TOOLS:
                continue
            data = _as_dict(part.content)
            items = data.get("passages", []) if isinstance(data, dict) else []
            if isinstance(data, dict) and "chunk_id" in data:
                items = [data]
            for p in items:
                if isinstance(p, dict) and "chunk_id" in p:
                    found.setdefault(int(p["chunk_id"]), p)
    return list(found.values())


def render_answer(
    draft: dict[str, Any], retrieved: list[dict[str, Any]]
) -> tuple[str, list[dict[str, Any]], list[int]]:
    """Replace [#id] markers by labels; return (text, citations, invalid ids)."""
    by_id = {int(p["chunk_id"]): p for p in retrieved}
    used: list[int] = []
    invalid: list[int] = []

    def repl(m: re.Match[str]) -> str:
        labels = []
        for raw in re.findall(r"\d+", m.group(1)):
            cid = int(raw)
            if cid in by_id:
                labels.append(_label(by_id[cid]))
                if cid not in used:
                    used.append(cid)
            else:
                invalid.append(cid)
        return " ".join(dict.fromkeys(labels))

    text = _MARKER.sub(repl, draft.get("answer", ""))
    text = re.sub(r"\s+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()
    citations = [
        {
            "chunk_id": cid,
            "source": by_id[cid].get("source"),
            "section": by_id[cid].get("section"),
            "page": by_id[cid].get("page"),
            "label": _label(by_id[cid]),
        }
        for cid in used
    ]
    return text, citations, invalid


def previous_working_day(d: date, state: str) -> date:
    feiertage = holidays.country_holidays("DE", subdiv=state, years=[d.year - 1, d.year])
    while d.weekday() >= 5 or d in feiertage:
        d -= timedelta(days=1)
    return d


_ACTION_TEXT = {
    "de": {
        "done_reminder": "Die Erinnerung für den {date} wurde angelegt ({file}).",
        "done_draft": "Der Antwortentwurf wurde gespeichert ({file}).",
        "rejected": "In Ordnung, ich habe nichts angelegt.",
        "rate_limited": "Das Tageslimit für Aktionen ist erreicht; es wurde nichts angelegt.",
    },
    "en": {
        "done_reminder": "The reminder for {date} has been created ({file}).",
        "done_draft": "The draft reply has been saved ({file}).",
        "rejected": "Understood, I did not create anything.",
        "rate_limited": "The daily action limit is reached; nothing was created.",
    },
    "fa": {
        "done_reminder": "یادآور برای تاریخ {date} ساخته شد ({file}).",
        "done_draft": "پیش‌نویس پاسخ ذخیره شد ({file}).",
        "rejected": "باشه، چیزی ساخته نشد.",
        "rate_limited": "سقف روزانهٔ اقدام‌ها پر شده است؛ چیزی ساخته نشد.",
    },
}


def _traced(
    name: str, fn: Callable[[AgentState], Awaitable[dict[str, Any]]], as_type: str = "span"
) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    async def wrapper(state: AgentState) -> dict[str, Any]:
        with tracing.observation(name, as_type=as_type) as obs:
            out = await fn(state)
            obs.update(output={k: v for k, v in out.items() if k not in ("retrieved", "history")})
            return out

    wrapper.__name__ = name
    return wrapper


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------


def build_graph(deps: AgentDeps, checkpointer: Any = None) -> Any:  # noqa: PLR0915 - one closure per node
    s = deps.settings

    def actions_today(user: str) -> int:
        return deps.audit.count_today(user_id=user, event="action_executed") if deps.audit else 0

    async def guard_input(state: AgentState) -> dict[str, Any]:
        raw = (state.get("message") or "").strip()[:2000]
        check = check_message(raw, s, owner=state["user_id"], vault=deps.vault)
        out: dict[str, Any] = {
            "message": check.text,  # masked from here on: the LLM never sees the raw text
            "guardrails": {"input": check.decisions()},
            "security_notices": check.notices(),
        }
        if check.blocked:
            out |= {"blocked": True, "answer": BLOCKED_ANSWER, "citations": []}
        return out

    async def understand_letter(state: AgentState) -> dict[str, Any]:
        user, msg = state["user_id"], state["message"]
        if state.get("letter_id"):
            stored = deps.letters.get(uuid.UUID(str(state["letter_id"])), owner=user)
            if stored is None:  # not found or not the caller's letter
                return {
                    "letter": None,
                    "letter_id": None,
                    "notes": [*state.get("notes", []), "letter_id not found for this user"],
                }
            return {
                "letter": stored.brief.model_dump(mode="json"),
                "letter_id": str(stored.id),
                "security_notices": [*state.get("security_notices", []), *stored.security_notices],
            }
        mentions = any(w in msg.lower() for w in _LETTER_WORDS)
        if state.get("letter") and not mentions:
            return {}  # keep the letter of this conversation
        if not mentions and state.get("letter") is None:
            return {}
        recent = deps.letters.recent(owner=user, limit=10)
        refs = [
            LetterRef(str(lt.id), lt.filename, lt.brief.absender, lt.created_at.date())
            for lt in recent
        ]
        ref = resolve_letter(msg, refs, today=deps.today())
        if ref is None:
            return {}
        chosen = next(lt for lt in recent if str(lt.id) == ref.id)
        return {"letter": chosen.brief.model_dump(mode="json"), "letter_id": ref.id}

    async def agent(state: AgentState) -> dict[str, Any]:
        prompt = load_prompt(*AGENT_PROMPT)
        prompt_text = prompt.text.replace("{reminder_days_before}", str(s.reminder_days_before))
        prompt = type(prompt)(prompt.name, prompt.version, prompt_text)
        history = state.get("history", [])[-6:]
        hist = (
            "<<<HISTORY\n"
            + "\n".join(f"{h['role']}: {h['content']}" for h in history)
            + "\nHISTORY>>>\n"
            if history
            else ""
        )
        letter = Brief.model_validate(state["letter"]) if state.get("letter") else None
        user_input = (
            f"{hist}{facts_block(letter)}Today: {deps.today().isoformat()}\n\n"
            f"User message: {state['message']}"
        )
        local = FunctionToolset[Any]()

        @local.tool_plain
        def compute_deadline_tool(start: date, amount: int, unit: str = "days") -> dict[str, Any]:
            """Deadline `amount` days/weeks/months after `start`, moved to the next working
            day for weekends and public holidays (§ 108 Abs. 3 AO / § 193 BGB)."""
            u: Literal["days", "weeks", "months"] = (
                unit if unit in ("days", "weeks", "months") else "days"  # type: ignore[assignment]
            )
            if amount < 0:
                # Tool errors go back to the model as feedback it can act on, instead of
                # crashing the request (a negative offset is not a legal deadline).
                raise ModelRetry(
                    "amount must be >= 0: this tool counts forward from a start date. "
                    "Reminder dates are set by the system; do not compute them."
                )
            return compute_deadline(start, amount, u, state=s.holiday_state).model_dump(mode="json")

        result = await deps.llm.run_agent(
            prompt,
            user_input,
            AgentDecision,
            purpose="agent",
            toolsets=[deps.toolset_for(state["user_id"]), local],
        )
        tools = [
            p.tool_name
            for m in result.messages
            for p in getattr(m, "parts", [])
            if isinstance(p, ToolCallPart)
            and p.tool_name in (*KNOWLEDGE_TOOLS, "compute_deadline_tool")
        ]
        return {
            "draft": result.output.model_dump(mode="json"),
            "retrieved": passages_from_messages(result.messages),
            "tools_called": tools,
        }

    async def propose_action(state: AgentState) -> dict[str, Any]:
        action = (state.get("draft") or {}).get("proposed_action")
        notes = list(state.get("notes", []))
        if not action:
            return {"pending_action": None}
        if actions_today(state["user_id"]) >= s.action_rate_limit_per_day:
            notes.append("action dropped: daily limit reached")
            return {
                "pending_action": None,
                "notes": notes,
                "action_result": {"status": "rate_limited", "type": action["type"]},
            }
        if action["type"] == "create_reminder":
            frist = (state.get("letter") or {}).get("frist")
            when = action.get("reminder_date")
            if when is None and frist:
                when = previous_working_day(
                    date.fromisoformat(frist) - timedelta(days=s.reminder_days_before),
                    s.holiday_state,
                ).isoformat()
            if when is None or date.fromisoformat(when) < deps.today():
                notes.append("reminder dropped: no future date")
                return {"pending_action": None, "notes": notes}
            action = {
                **action,
                "reminder_date": when,
                "reminder_title": action.get("reminder_title") or "Frist beachten",
                "deadline": frist,
            }
        elif not action.get("reply_body_markdown"):
            notes.append("draft dropped: empty body")
            return {"pending_action": None, "notes": notes}
        return {"pending_action": action, "notes": notes}

    async def human_approval(state: AgentState) -> dict[str, Any]:
        # Nothing before interrupt(): on resume LangGraph re-runs this node from the start.
        decision = interrupt({"kind": "approval_required", "action": state["pending_action"]})
        if not isinstance(decision, dict):
            decision = {"approved": bool(decision)}
        return {
            "approval": {
                "approved": bool(decision.get("approved")),
                "comment": decision.get("comment"),
            }
        }

    async def execute_action(state: AgentState) -> dict[str, Any]:
        action = state.get("pending_action") or {}
        if not (state.get("approval") or {}).get("approved"):
            return {"action_result": {"status": "rejected", "type": action.get("type")}}
        user = state["user_id"]
        # Checked again here, not only at proposal time: several threads of one user
        # can wait for approval at once; the limit counts what was really executed.
        if actions_today(user) >= s.action_rate_limit_per_day:
            return {"action_result": {"status": "rate_limited", "type": action.get("type")}}
        # Files are for the user: write real values, not tokens.
        mapping = deps.vault.mapping(user) if deps.vault else None
        if action.get("type") == "create_reminder":
            on = date.fromisoformat(action["reminder_date"])
            letter = state.get("letter") or {}
            desc = (
                f"{letter.get('absender', '')}: {letter.get('aktion', '')}. "
                f"Frist: {action.get('deadline') or '-'}. Erstellt von LetterLens."
            )
            path = write_reminder_ics(
                s.outbox_dir,
                user,
                on=on,
                title=restore(action["reminder_title"], mapping),
                description=restore(desc, mapping),
            )
        else:
            path = write_reply_draft(
                s.outbox_dir,
                user,
                subject=restore(action.get("reply_subject") or "Antwort", mapping),
                body_markdown=restore(action["reply_body_markdown"], mapping),
            )
        log.info("executed %s for %s -> %s", action.get("type"), user, path)
        if deps.audit:
            deps.audit.record(
                AuditEvent(
                    event="action_executed",
                    user_id=user,
                    outcome="done",
                    tools_called=[str(action.get("type"))],
                    approval=state.get("approval"),
                )
            )
        return {
            "action_result": {
                "status": "done",
                "type": action.get("type"),
                "file": str(path),
                "date": action.get("reminder_date"),
            }
        }

    async def compose_answer(state: AgentState) -> dict[str, Any]:
        draft = state.get("draft") or {"answer": "", "language": "de"}
        text, citations, invalid = render_answer(draft, state.get("retrieved", []))
        # Only the server reports side effects; the model's own claims are removed.
        text, scrubbed = scrub_action_claims(text)
        result = state.get("action_result")
        if result:
            lang = draft.get("language", "de")
            t = _ACTION_TEXT.get(lang, _ACTION_TEXT["de"])
            shown_date = result.get("date")
            if shown_date and lang != "en":
                shown_date = date.fromisoformat(shown_date).strftime("%d.%m.%Y")
            file_name = Path(result["file"]).name if result.get("file") else ""
            if result["status"] in ("rejected", "rate_limited"):
                text += "\n\n" + t[result["status"]]
            elif result["type"] == "create_reminder":
                text += "\n\n" + t["done_reminder"].format(date=shown_date, file=file_name)
            else:
                text += "\n\n" + t["done_draft"].format(file=file_name)
        notes = list(state.get("notes", []))
        if invalid:
            notes.append(f"dropped invalid citations: {invalid}")
        if scrubbed:
            notes.append(f"removed {scrubbed} unfounded action claim(s)")
        history = [
            *state.get("history", []),
            {"role": "user", "content": state["message"]},
            {"role": "assistant", "content": text},
        ]
        return {"answer": text, "citations": citations, "history": history[-20:], "notes": notes}

    async def guard_output(state: AgentState) -> dict[str, Any]:
        if state.get("blocked"):
            return {}
        user = state["user_id"]
        notices = list(state.get("security_notices", []))
        citations = list(state.get("citations", []))
        retrieved = list(state.get("retrieved", []))
        dropped: list[int] = []
        if deps.visible_owners is not None:
            ids = [int(p["chunk_id"]) for p in retrieved]
            visible = deps.visible_owners(ids, user)
            dropped = [i for i in ids if i not in visible]
            citations = [c for c in citations if int(c["chunk_id"]) in visible]
            retrieved = [p for p in retrieved if int(p["chunk_id"]) in visible]
            if dropped:
                notices.append("Quellen eines anderen Nutzers wurden entfernt.")
        ungrounded = ungrounded_sentences(state.get("answer") or "") if retrieved else []
        if ungrounded:
            notices.append(
                f"{len(ungrounded)} Aussage(n) ohne Quellenangabe - bitte mit Vorsicht lesen."
            )
        result = state.get("action_result") or {}
        if result.get("status") == "rate_limited":
            notices.append("Tageslimit für Aktionen erreicht.")
        guardrails = {
            **state.get("guardrails", {}),
            "output": {"dropped_foreign_chunks": dropped, "ungrounded_sentences": len(ungrounded)},
        }
        return {
            "citations": citations,
            "retrieved": retrieved,
            "security_notices": list(dict.fromkeys(notices)),
            "guardrails": guardrails,
        }

    def after_agent(state: AgentState) -> str:
        return (
            "propose_action"
            if (state.get("draft") or {}).get("proposed_action")
            else "compose_answer"
        )

    def after_proposal(state: AgentState) -> str:
        return "human_approval" if state.get("pending_action") else "compose_answer"

    # Typed as Any: LangGraph's overloaded add_node() makes mypy infer `Never` for nodes.
    g: Any = StateGraph(AgentState)
    g.add_node("guard_input", _traced("guard_input", guard_input, "guardrail"))
    g.add_node("understand_letter", _traced("understand_letter", understand_letter))
    g.add_node("agent", _traced("agent", agent, "agent"))
    g.add_node("propose_action", _traced("propose_action", propose_action))
    g.add_node("human_approval", human_approval)  # not wrapped: interrupt() must propagate
    g.add_node("execute_action", _traced("execute_action", execute_action, "tool"))
    g.add_node("compose_answer", _traced("compose_answer", compose_answer))
    g.add_node("guard_output", _traced("guard_output", guard_output, "guardrail"))
    g.add_edge(START, "guard_input")
    g.add_conditional_edges(
        "guard_input",
        lambda st: "guard_output" if st.get("blocked") else "understand_letter",
        ["understand_letter", "guard_output"],
    )
    g.add_edge("understand_letter", "agent")
    g.add_conditional_edges("agent", after_agent, ["propose_action", "compose_answer"])
    g.add_conditional_edges("propose_action", after_proposal, ["human_approval", "compose_answer"])
    g.add_edge("human_approval", "execute_action")
    g.add_edge("execute_action", "compose_answer")
    g.add_edge("compose_answer", "guard_output")
    g.add_edge("guard_output", END)
    return g.compile(checkpointer=checkpointer)
