"""Offline mode acceptance test (spec Phase 6): no connection may leave localhost.

Real wiring: the app's own LLM client (provider forced to Ollama), Postgres, the
PII vault and the audit log. "Ollama" is a fake OpenAI-compatible server on
127.0.0.1. Cloud settings are deliberately present (Gemini key, Langfuse Cloud
keys) to prove that offline mode ignores them. A socket guard records every
connection or DNS lookup to a non-local address and the test fails on any.
"""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest
from fastapi.testclient import TestClient

from letterlens.config import get_settings
from letterlens.ingestion.embedders import LocalEmbedder, make_embedder
from letterlens.llm.usage import InMemoryUsageStore
from letterlens.offline import is_local_host
from letterlens.retrieval.retriever import RetrievalResult, RetrievedChunk, StageScores
from tests.fakes import REFERENCE_BRIEF

pytestmark = pytest.mark.db
LETTER = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "letters" / "letter_001.pdf"


class FakeOllama(BaseHTTPRequestHandler):
    """Answers /v1/chat/completions like Ollama's OpenAI-compatible API."""

    requests: ClassVar[list[dict[str, Any]]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append(body)
        schema = json.dumps(body.get("response_format") or body.get("tools") or {})
        if '"queries"' in schema:
            content: dict[str, Any] = {"language": "de", "queries": ["Schätzung § 162 AO"]}
        elif '"cited"' in schema:
            content = {
                "answer": "Das Finanzamt kann schätzen [1].",
                "cited": [1],
                "answerable": True,
                "confidence": "high",
            }
        else:
            content = {**REFERENCE_BRIEF, "aktenzeichen": "<STEUERNUMMER_1>"}
        reply = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(content)},
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:  # keep test output quiet
        pass


@pytest.fixture
def fake_ollama() -> Iterator[str]:
    FakeOllama.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
def no_outbound(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record (and refuse) every connection / DNS lookup to a non-local address."""
    blocked: list[str] = []
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def host_of(address: Any) -> str:
        return str(address[0]) if isinstance(address, tuple) else str(address)

    def check(host: str) -> None:
        if not (is_local_host(host) or host.startswith("/")):  # "/" = unix socket
            blocked.append(host)
            raise ConnectionRefusedError(f"offline test: blocked connection to {host}")

    def connect(self: socket.socket, address: Any) -> Any:
        check(host_of(address))
        return real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> Any:
        check(host_of(address))
        return real_connect_ex(self, address)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host is not None:
            check(host.decode() if isinstance(host, bytes) else str(host))
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return blocked


def test_the_guard_itself_catches_outbound_connections(no_outbound: list[str]) -> None:
    # Without this, a guard that patches the wrong function would pass everything.
    import httpx

    with pytest.raises((ConnectionRefusedError, httpx.ConnectError)):
        httpx.get("https://generativelanguage.googleapis.com", timeout=2)
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("8.8.8.8", 53), timeout=2)
    assert "generativelanguage.googleapis.com" in no_outbound and "8.8.8.8" in no_outbound


class StubRetriever:
    async def retrieve(self, query: str, *, user_id: str | None, alt_queries: Any = ()) -> Any:
        chunk = RetrievedChunk(
            id=1,
            source="ao_schaetzung",
            page=None,
            section="§ 162 AO",
            content="§ 162 AO – Schätzung ...",
            scores=StageScores(),
        )
        return RetrievalResult(query=query, index="t", chunks=[chunk], queries=[query])


def test_offline_mode_sends_nothing_outside_localhost(
    database_url: str,
    fake_ollama: str,
    no_outbound: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env = {
        "OFFLINE_MODE": "true",
        "LLM_PROVIDER": "gemini",  # overridden by offline mode
        "GOOGLE_API_KEY": "not-a-real-key",
        "LLM_MODEL_DEV": "cloud-model",
        "EMBEDDER": "gemini",  # overridden by offline mode
        "OLLAMA_HOST": fake_ollama,
        "OLLAMA_MODEL": "fake-local-model",
        "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
        "LANGFUSE_SECRET_KEY": "sk-lf-test",
        "LANGFUSE_HOST": "https://cloud.langfuse.com",  # must be ignored
        "OTEL_EXPORTER_OTLP_ENDPOINT": "https://otlp.example.com",  # must be ignored
        "LLM_CACHE_ENABLED": "false",
        "PII_SPACY_MODEL": "de_core_news_sm",
        "DATABASE_URL": database_url,
        "OUTBOX_DIR": str(tmp_path),
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    s = get_settings()

    from letterlens.api.deps import get_retriever
    from letterlens.api.main import create_app
    from letterlens.observability.tracing import tracing

    assert isinstance(make_embedder(s, InMemoryUsageStore()), LocalEmbedder)
    app = create_app()
    app.dependency_overrides[get_retriever] = StubRetriever
    user = {"X-User-Id": "offline-test"}
    try:
        with TestClient(app) as api:  # runs the lifespan: tracing.configure(...)
            assert not tracing.enabled, "Langfuse Cloud must stay off in offline mode"
            r = api.post(
                "/letters/extract",
                headers=user,
                files={"file": ("b.pdf", LETTER.read_bytes(), "application/pdf")},
            )
            assert r.status_code == 200, r.text
            assert r.json()["meta"]["model"] == "fake-local-model"
            r = api.post("/ask", headers=user, json={"question": "Was passiert ohne Belege?"})
            assert r.status_code == 200, r.text
            assert r.json()["citations"], r.text
    finally:
        tracing.disable()
        from letterlens.db import connect

        with connect(database_url) as conn:
            for table, col in (
                ("letters", "owner"),
                ("pii_vault", "owner"),
                ("audit_log", "user_id"),
            ):
                conn.execute(f"DELETE FROM {table} WHERE {col} = 'offline-test'")
    assert len(FakeOllama.requests) == 3  # extraction, query rewrite, answer
    assert all(req["model"] == "fake-local-model" for req in FakeOllama.requests)
    assert no_outbound == [], f"connections left localhost: {no_outbound}"
