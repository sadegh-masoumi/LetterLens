"""`.env.example` must parse the same way for python-dotenv and docker compose."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from letterlens.config import Settings

ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"


def test_no_inline_comment_after_an_empty_value() -> None:
    # docker compose reads `KEY=   # comment` as the value "# comment" (python-dotenv: empty).
    # Found by the fresh-clone test: MCP_URL became "# empty = in-process MCP server; ...".
    bad = [ln for ln in ENV_EXAMPLE.read_text().splitlines() if re.match(r"^[A-Z0-9_]+=\s+#", ln)]
    assert bad == []


def test_every_setting_in_env_example_exists() -> None:
    keys = {m.group(1).lower() for m in re.finditer(r"(?m)^([A-Z0-9_]+)=", ENV_EXAMPLE.read_text())}
    unknown = keys - set(Settings.model_fields) - {"google_api_key"}
    assert unknown == set(), f"keys in .env.example that Settings does not know: {unknown}"


def test_mcp_url_rejects_a_leaked_comment() -> None:
    with pytest.raises(ValueError, match="MCP_URL"):
        Settings(mcp_url="# empty = in-process MCP server")
    assert Settings(mcp_url="http://localhost:8001/mcp").mcp_url == "http://localhost:8001/mcp"
