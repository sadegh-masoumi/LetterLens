"""Per-request id + root trace (pure ASGI middleware, so tracing context reaches the endpoint)."""

from __future__ import annotations

import re
from typing import Any

from letterlens.observability.logging import request_id_var
from letterlens.observability.tracing import new_trace_id, tracing

_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_USER = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class RequestTracingMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["path"].startswith("/health"):
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        incoming = headers.get("x-request-id", "").lower()
        rid = incoming if _HEX32.match(incoming) else new_trace_id()
        user = headers.get("x-user-id")
        user = user if user and _USER.match(user) else None
        status: dict[str, int] = {}

        async def send_with_id(message: Any) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
                message["headers"] = [*message.get("headers", []), (b"x-request-id", rid.encode())]
            await send(message)

        token = request_id_var.set(rid)
        try:
            with tracing.trace(
                f"{scope['method']} {scope['path']}", trace_id=rid, user_id=user, tags=["api"]
            ) as root:
                await self.app(scope, receive, send_with_id)
                root.update(metadata={"status": status.get("code")})
        finally:
            request_id_var.reset(token)
