"""FastAPI application."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Response, status
from pydantic import BaseModel

from letterlens import __version__, db
from letterlens.api.ask import router as ask_router
from letterlens.api.chat import router as chat_router
from letterlens.api.errors import install_error_handlers
from letterlens.api.letters import router as letters_router
from letterlens.api.middleware import RequestTracingMiddleware
from letterlens.config import get_settings
from letterlens.observability.logging import setup_json_logging
from letterlens.observability.tracing import tracing
from letterlens.offline import offline_problems

log = logging.getLogger(__name__)

DISCLAIMER = (
    "LetterLens provides general information, not legal or tax advice. "
    "LetterLens bietet allgemeine Informationen, keine Rechts- oder Steuerberatung."
)


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str = __version__


class Readiness(BaseModel):
    status: Literal["ready", "not_ready"]
    database: Literal["ok", "unavailable"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s = get_settings()
    setup_json_logging(s.log_level)
    if s.offline_mode:
        for problem in offline_problems(s):
            log.warning("offline mode: %s", problem)
        log.info("offline mode: Ollama at %s, local embeddings and reranker", s.ollama_host)
    tracing.configure(s)
    yield
    tracing.flush()  # send buffered spans before the process exits
    pool = getattr(app.state, "agent_pool", None)
    if pool is not None:  # the agent's checkpointer connection pool
        await pool.close()


def create_app() -> FastAPI:
    app = FastAPI(
        title="LetterLens", version=__version__, description=DISCLAIMER, lifespan=lifespan
    )
    app.add_middleware(RequestTracingMiddleware)

    @app.get("/health", response_model=Health, tags=["ops"])
    def health() -> Health:
        """Liveness: the process is up. Does not touch dependencies."""
        return Health()

    @app.get("/health/ready", response_model=Readiness, tags=["ops"])
    def ready(response: Response) -> Readiness:
        """Readiness: dependencies (Postgres) are reachable. 503 otherwise."""
        db_ok = db.ping(get_settings().database_url)
        if not db_ok:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return Readiness(
            status="ready" if db_ok else "not_ready",
            database="ok" if db_ok else "unavailable",
        )

    app.include_router(letters_router)
    app.include_router(ask_router)
    app.include_router(chat_router)
    install_error_handlers(app)
    return app


app = create_app()
