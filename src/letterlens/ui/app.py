"""Streamlit UI (placeholder until Phase 4).

Run with `make ui`.
"""

from __future__ import annotations

import httpx
import streamlit as st

from letterlens.api.main import DISCLAIMER
from letterlens.config import get_settings

st.set_page_config(page_title="LetterLens", page_icon="✉️")
st.title("LetterLens")
st.caption("Behördenbriefe verstehen — understand German official letters.")
st.warning(DISCLAIMER)

api = get_settings().api_base_url
try:
    ready = httpx.get(f"{api}/health/ready", timeout=3).json()
    st.success(f"API reachable at {api}: {ready['status']} (database: {ready['database']})")
except httpx.HTTPError:
    st.error(f"API not reachable at {api}. Start it with `make run`.")

st.info("Upload, chat, sources and approval cards arrive in Phase 4.")
