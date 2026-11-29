"""Run the knowledge server standalone.

    python -m letterlens.mcp_server --transport http    # streamable HTTP on MCP_HOST:MCP_PORT/mcp
    python -m letterlens.mcp_server --transport stdio   # for MCP Inspector / Claude Desktop

Over HTTP the caller's identity is the `X-User-Id` header; over stdio it is
`MCP_STDIO_USER` (unset = public documents only).
"""

from __future__ import annotations

import argparse
import functools
import logging
import os

from letterlens.config import get_settings
from letterlens.mcp_server.server import build_server, services_from_settings

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


def main() -> None:
    p = argparse.ArgumentParser(description="LetterLens MCP knowledge server")
    p.add_argument("--transport", choices=["stdio", "http"], default="http")
    args = p.parse_args()
    # stdio: stdout carries the protocol, so logs must go to stderr only.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")

    s = get_settings()
    services = functools.cache(lambda: services_from_settings(s))  # load on first tool call
    if args.transport == "stdio":
        build_server(services, fixed_user=s.mcp_stdio_user).run("stdio")
    else:
        build_server(services).run("streamable-http", host=s.mcp_host, port=s.mcp_port)


if __name__ == "__main__":
    main()
