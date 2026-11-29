"""Tracing with an in-memory OTel exporter (no Langfuse server, no network)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from letterlens.api.main import create_app
from letterlens.letters.models import Brief
from letterlens.observability.tracing import tracing
from letterlens.prompts import Prompt
from tests.fakes import REFERENCE_BRIEF, ScriptedModel, fake_settings, make_client


@pytest.fixture
def exporter(tmp_path: Path) -> Iterator[InMemorySpanExporter]:
    exp = InMemorySpanExporter()
    tracing.configure(
        # Langfuse keeps one resource manager per public key: a unique key per test
        # gives each test its own exporter.
        fake_settings(
            tmp_path, langfuse_public_key=f"pk-{uuid.uuid4().hex}", langfuse_secret_key="sk"
        ),
        span_exporter=exp,
    )
    assert tracing.enabled
    yield exp
    tracing.disable()


def spans(exp: InMemorySpanExporter) -> dict[str, dict[str, object]]:
    tracing.flush()
    return {s.name: dict(s.attributes or {}) for s in exp.get_finished_spans()}


def test_disabled_without_keys_is_noop(tmp_path: Path) -> None:
    tracing.configure(fake_settings(tmp_path))
    assert not tracing.enabled
    with tracing.trace("x") as root, tracing.observation("y") as obs:
        root.update(output=1)
        obs.update(output=2)
    assert tracing.current_trace_id() is None


def test_offline_mode_never_sends_to_cloud(tmp_path: Path) -> None:
    tracing.configure(fake_settings(tmp_path, langfuse_public_key="pk", langfuse_secret_key="sk",
                                    offline_mode=True))  # fmt: skip
    assert not tracing.enabled


def test_llm_call_becomes_generation_with_usage(
    tmp_path: Path, exporter: InMemorySpanExporter
) -> None:
    client = make_client(tmp_path, ScriptedModel(REFERENCE_BRIEF))
    with tracing.trace("unit-test", trace_id="ab" * 16, user_id="alice"):
        asyncio.run(client.run_structured(Prompt("extract_letter", 1, "x"), "in", Brief,
                                          purpose="extract_letter"))  # fmt: skip
    got = spans(exporter)
    assert "extract_letter" in got and "unit-test" in got
    gen = got["extract_letter"]
    assert gen.get("langfuse.observation.type") == "generation"
    assert gen.get("langfuse.observation.model.name") == "test-model"
    assert "input" in str(gen.get("langfuse.observation.usage_details"))
    root = exporter.get_finished_spans()[-1]
    assert format(root.context.trace_id, "032x") == "ab" * 16


def test_request_id_header_equals_trace_id(exporter: InMemorySpanExporter) -> None:
    api = TestClient(create_app())
    r = api.get("/chunks/1")  # 401 without header, still traced
    rid = r.headers["x-request-id"]
    assert len(rid) == 32
    tracing.flush()
    root = next(s for s in exporter.get_finished_spans() if s.name == "GET /chunks/1")
    assert format(root.context.trace_id, "032x") == rid
    assert "x-request-id" not in TestClient(create_app()).get("/health").headers


def test_spans_also_go_to_otlp_endpoint(tmp_path: Path) -> None:
    """OTEL_EXPORTER_OTLP_ENDPOINT adds a second exporter (e.g. Grafana Tempo)."""
    import http.server
    import threading

    received: list[tuple[str, str | None]] = []

    class Receiver(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("content-length", 0)))
            received.append((self.path, self.headers.get("content-type")))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Receiver)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        tracing.configure(
            fake_settings(
                tmp_path,
                langfuse_public_key=f"pk-{uuid.uuid4().hex}",
                langfuse_secret_key="sk",
                otel_exporter_otlp_endpoint=f"http://127.0.0.1:{srv.server_address[1]}",
            ),
            span_exporter=InMemorySpanExporter(),  # keep Langfuse export local
        )
        with tracing.trace("otlp-check"):
            pass
        tracing.flush()
        assert received == [("/v1/traces", "application/x-protobuf")]
    finally:
        tracing.disable()
        srv.shutdown()
