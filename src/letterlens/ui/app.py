"""LetterLens Streamlit UI: upload a letter, chat with the agent, approve actions.

Run with `make ui` (needs the API: `make run`). The UI only talks to the API;
identity is the demo `X-User-Id` header chosen in the sidebar.
"""

from __future__ import annotations

from typing import Any

import httpx
import streamlit as st

from letterlens.api.main import DISCLAIMER
from letterlens.config import get_settings

API = get_settings().api_base_url
TIMEOUT = httpx.Timeout(180.0)

st.set_page_config(page_title="LetterLens", page_icon="✉️", layout="wide")
ss = st.session_state
ss.setdefault("messages", [])  # [{"role", "content", "citations", "sources"}]
# The thread id and user also live in the URL (?thread=…&user=…): a browser reload
# starts a new Streamlit session, and the pending approval must survive it.
ss.setdefault("thread_id", st.query_params.get("thread"))
ss.setdefault("letter", None)
ss.setdefault("letter_id", None)
ss.setdefault("pending", None)


def api(method: str, path: str, **kwargs: Any) -> dict[str, Any] | None:
    try:
        r = httpx.request(
            method, f"{API}{path}", headers={"X-User-Id": ss.user_id}, timeout=TIMEOUT, **kwargs
        )
    except httpx.HTTPError as exc:
        st.error(
            f"API not reachable at {API} ({exc.__class__.__name__}). Start it with `make run`."
        )
        return None
    if r.status_code >= 400:
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        st.error(f"{r.status_code}: {body.get('detail') or body.get('error') or r.text[:200]}")
        return None
    return r.json()


def remember(resp: dict[str, Any]) -> None:
    ss.thread_id = resp["thread_id"]
    st.query_params["thread"] = resp["thread_id"]
    if resp.get("letter"):
        ss.letter = resp["letter"]
    ss.messages.append(
        {
            "role": "assistant",
            "content": resp["answer"],
            "citations": resp.get("citations", []),
            "sources": resp.get("sources", []),
            "notices": resp.get("security_notices", []),
        }
    )
    ss.pending = resp.get("pending_action") if resp["status"] == "awaiting_approval" else None


def new_conversation() -> None:
    for key in ("thread_id", "letter", "letter_id", "pending", "letter_notices"):
        ss[key] = None
    ss.messages = []
    st.query_params.pop("thread", None)


# --- Sidebar ---------------------------------------------------------------
with st.sidebar:
    st.title("✉️ LetterLens")
    ss.user_id = st.text_input(
        "Demo user (X-User-Id)", value=ss.get("user_id") or st.query_params.get("user", "alice")
    )
    st.query_params["user"] = ss.user_id
    st.caption("Each user only sees their own letters and conversations.")
    st.button("New conversation", on_click=new_conversation, use_container_width=True)
    st.divider()
    st.subheader("Your letter")
    upload = st.file_uploader("Upload a letter (PDF with text layer)", type=["pdf"])
    if upload is not None and st.button("Extract facts", use_container_width=True):
        with st.spinner("Reading the letter ..."):
            res = api(
                "POST",
                "/letters/extract",
                files={"file": (upload.name, upload.getvalue(), "application/pdf")},
            )
        if res:
            new_conversation()
            ss.letter, ss.letter_id = res["brief"], res["letter_id"]
            ss.letter_notices = res.get("security_notices", [])
    if ss.letter:
        b = ss.letter
        st.markdown(f"**{b['absender']}** · {b['datum']}")
        st.markdown(f"Frist: **{b.get('frist') or '–'}** · Betrag: {b.get('betrag') or '–'}")
        st.caption(b["aktion"])
        for notice in ss.get("letter_notices") or []:
            st.warning(f"🛡️ {notice}")
    st.divider()
    st.warning(DISCLAIMER)
    st.caption(
        "Prefer synthetic letters. Personal data is masked before any LLM call and restored "
        "only for you, but masking reduces risk; it is not a guarantee."
    )

# Restore a pending approval after a page reload or API restart (state is in Postgres).
if ss.thread_id and ss.pending is None and not ss.messages:
    restored = api("GET", f"/threads/{ss.thread_id}")
    if restored and restored["status"] == "awaiting_approval":
        remember(restored)

# --- Chat --------------------------------------------------------------------
st.header("Fragen zu Ihrem Schreiben · Questions about your letter")
for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        for notice in m.get("notices") or []:
            st.caption(f"🛡️ {notice}")
        if m.get("citations"):
            with st.expander(
                f"Sources ({len(m['citations'])} cited, {len(m['sources'])} retrieved)"
            ):
                cited = {c["chunk_id"] for c in m["citations"]}
                for s in m["sources"]:
                    mark = "✅ cited" if s["chunk_id"] in cited else "retrieved"
                    score = f" · score {s['score']:.2f}" if s.get("score") is not None else ""
                    st.markdown(
                        f"**{s.get('section') or s['source']}** — `{s['source']}`{score} · {mark}"
                    )
                    st.caption(s["content"][:600] + ("…" if len(s["content"]) > 600 else ""))

# --- Approval card -------------------------------------------------------------
if ss.pending:
    a = ss.pending
    with st.container(border=True):
        if a["type"] == "create_reminder":
            st.subheader("🗓️ Erinnerung anlegen?")
            st.markdown(
                f"**{a['reminder_title']}** am **{a['reminder_date']}** "
                f"(Frist: {a.get('deadline') or '–'})"
            )
        else:
            st.subheader("✍️ Antwortentwurf speichern?")
            st.markdown(f"**Betreff:** {a.get('reply_subject')}")
            st.markdown(a.get("reply_body_markdown") or "")
        st.caption(a.get("reason", ""))
        c1, c2 = st.columns(2)
        if c1.button("Approve", type="primary", use_container_width=True):
            res = api("POST", f"/threads/{ss.thread_id}/approve")
            if res:
                remember(res)
                st.rerun()
        if c2.button("Reject", use_container_width=True):
            res = api("POST", f"/threads/{ss.thread_id}/reject")
            if res:
                remember(res)
                st.rerun()

prompt = st.chat_input("z. B. Bis wann muss ich reagieren?", disabled=bool(ss.pending))
if prompt:
    ss.messages.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {"message": prompt, "thread_id": ss.thread_id}
    if ss.letter_id and ss.thread_id is None:
        payload["letter_id"] = ss.letter_id
    with st.spinner("Searching the law and thinking ..."):
        res = api("POST", "/chat", json=payload)
    if res:  # on failure, do not rerun: the error message must stay visible
        remember(res)
        st.rerun()
