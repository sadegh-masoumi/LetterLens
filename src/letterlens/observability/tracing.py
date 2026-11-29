"""Tracing: Langfuse (LLM observability) on top of OpenTelemetry.

One request = one trace. Inside it:
  * spans for each pipeline step (pdf parsing, retrieval and its stages),
  * one `generation` per LLM call (model, prompt version, tokens, cost),
  * scores from the LLM judge during eval runs.

The Langfuse SDK (v5) is built on OpenTelemetry: every observation is an OTel
span. We give it our own `TracerProvider`; if OTEL_EXPORTER_OTLP_ENDPOINT is
set, a second exporter on the same provider sends the identical spans to any
OTLP backend (Grafana Tempo, Jaeger). See README "Observability".

When Langfuse is not configured (no keys) - or in offline mode with a cloud
host - all functions here are cheap no-ops; code never needs `if tracing:`.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse

from letterlens.config import Settings
from letterlens.offline import is_local_host, is_local_url

log = logging.getLogger(__name__)


class _NoOpObservation:
    trace_id: str | None = None
    id: str | None = None

    def update(self, **_: Any) -> _NoOpObservation:
        return self


_NOOP = _NoOpObservation()


class Tracing:
    def __init__(self) -> None:
        self.client: Any = None  # langfuse.Langfuse when enabled
        self.provider: Any = None

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def configure(self, settings: Settings, *, span_exporter: Any = None) -> None:
        """Enable tracing if keys are set. `span_exporter` is for tests (in-memory)."""
        key = settings.langfuse_secret_key
        if not settings.langfuse_public_key or key is None:
            log.info("tracing disabled: LANGFUSE_PUBLIC_KEY/SECRET_KEY not set")
            return
        host = urlparse(settings.langfuse_host).hostname or ""
        if settings.offline_mode and not is_local_host(host):
            log.info("tracing disabled: offline mode and Langfuse host %s is not local", host)
            return

        from langfuse import Langfuse  # noqa: PLC0415
        from opentelemetry.sdk.resources import Resource  # noqa: PLC0415
        from opentelemetry.sdk.trace import TracerProvider  # noqa: PLC0415
        from opentelemetry.sdk.trace.export import BatchSpanProcessor  # noqa: PLC0415

        # Our own provider (not the global one), shared by Langfuse and OTLP.
        self.provider = TracerProvider(resource=Resource.create({"service.name": "letterlens"}))
        otlp = settings.otel_exporter_otlp_endpoint
        if otlp and settings.offline_mode and not is_local_url(otlp):
            log.info("OTLP export disabled: offline mode and %s is not local", otlp)
            otlp = None
        if otlp:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # noqa: PLC0415
                OTLPSpanExporter,
            )

            endpoint = otlp.rstrip("/") + "/v1/traces"
            self.provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
            )
            log.info("OTLP span export to %s", endpoint)
        self.client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=key.get_secret_value(),
            host=settings.langfuse_host,
            tracer_provider=self.provider,
            span_exporter=span_exporter,
            tracing_enabled=True,
        )
        log.info("tracing enabled: Langfuse at %s", settings.langfuse_host)

    def disable(self) -> None:
        if self.client is not None:
            self.client.flush()
        self.client = None

    # --- API used by the application -----------------------------------------

    @contextmanager
    def trace(
        self,
        name: str,
        *,
        trace_id: str | None = None,
        user_id: str | None = None,
        input: Any = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        """Root observation of a new trace; `trace_id` = 32 hex chars (we pass the request id)."""
        if not self.enabled:
            yield _NOOP
            return
        from langfuse import propagate_attributes  # noqa: PLC0415

        ctx = {"trace_id": trace_id} if trace_id else None
        with (
            self.client.start_as_current_observation(
                name=name, as_type="span", input=input, trace_context=ctx
            ) as root,
            propagate_attributes(user_id=user_id, tags=tags, metadata=metadata, trace_name=name),
        ):
            yield root

    @contextmanager
    def observation(self, name: str, *, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
        """Child observation of the current one (span, generation, retriever, evaluator...)."""
        if not self.enabled:
            yield _NOOP
            return
        with self.client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:
            yield obs

    @contextmanager
    def session(self, session_id: str) -> Iterator[None]:
        """Group traces (e.g. the request that paused for approval and the one that
        resumed it) into one Langfuse session; we use the agent thread id."""
        if not self.enabled:
            yield
            return
        from langfuse import propagate_attributes  # noqa: PLC0415

        with propagate_attributes(session_id=session_id):
            yield

    def update_current(self, **kwargs: Any) -> None:
        """Update the innermost open observation (e.g. the request's root: input/output)."""
        if self.enabled:
            self.client.update_current_span(**kwargs)

    def current_trace_id(self) -> str | None:
        return self.client.get_current_trace_id() if self.enabled else None

    def score(
        self, trace_id: str | None, name: str, value: float, comment: str | None = None
    ) -> None:
        if self.enabled and trace_id:
            self.client.create_score(trace_id=trace_id, name=name, value=value, comment=comment)

    def flush(self) -> None:
        if self.enabled:
            self.client.flush()  # Langfuse's processor
            self.provider.force_flush()  # every other processor (OTLP)


def new_trace_id() -> str:
    """32 lowercase hex chars: valid as OTel/Langfuse trace id and as our request id."""
    return uuid.uuid4().hex


tracing = Tracing()
