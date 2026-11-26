"""FastAPI application."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, Response, status
from pydantic import BaseModel

from letterlens import __version__, db
from letterlens.api.ask import router as ask_router
from letterlens.api.errors import install_error_handlers
from letterlens.api.letters import router as letters_router
from letterlens.config import get_settings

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


def create_app() -> FastAPI:
    app = FastAPI(title="LetterLens", version=__version__, description=DISCLAIMER)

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
    install_error_handlers(app)
    return app


app = create_app()
