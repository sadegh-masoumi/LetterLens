"""Turn internal and provider errors into clear API errors (no stack traces to clients)."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from pydantic_ai import ModelAPIError, UnexpectedModelBehavior

from letterlens.ingestion.pdf import PdfError
from letterlens.ingestion.store import IndexMismatchError
from letterlens.llm.client import LLMConfigError
from letterlens.llm.usage import BudgetExceededError

log = logging.getLogger(__name__)


def _error(code: int, kind: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=code, content={"error": kind, "detail": detail})


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(PdfError)
    async def _pdf(_: Request, exc: PdfError) -> JSONResponse:
        return _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid_pdf", str(exc))

    @app.exception_handler(IndexMismatchError)
    async def _index(_: Request, exc: IndexMismatchError) -> JSONResponse:
        return _error(status.HTTP_409_CONFLICT, "index_mismatch", str(exc))

    @app.exception_handler(BudgetExceededError)
    async def _budget(_: Request, exc: BudgetExceededError) -> JSONResponse:
        return _error(status.HTTP_429_TOO_MANY_REQUESTS, "token_budget_exceeded", str(exc))

    @app.exception_handler(LLMConfigError)
    async def _config(_: Request, exc: LLMConfigError) -> JSONResponse:
        return _error(status.HTTP_503_SERVICE_UNAVAILABLE, "llm_not_configured", str(exc))

    @app.exception_handler(ModelAPIError)
    async def _provider(_: Request, exc: ModelAPIError) -> JSONResponse:
        # Full details go to the server log only; the client gets the error class.
        log.warning("LLM provider error: %r", exc)
        return _error(
            status.HTTP_502_BAD_GATEWAY,
            "llm_provider_error",
            f"the language model provider failed ({type(exc).__name__}); try again later",
        )

    @app.exception_handler(UnexpectedModelBehavior)
    async def _invalid_output(_: Request, exc: UnexpectedModelBehavior) -> JSONResponse:
        log.warning("LLM returned unusable output: %r", exc)
        return _error(
            status.HTTP_502_BAD_GATEWAY,
            "llm_invalid_output",
            "the language model did not return a valid result for this letter",
        )

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        # Anything else: full traceback in the server log (with request id), a generic
        # JSON error for the client - never a stack trace in the UI.
        log.exception("unhandled error: %r", exc)
        return _error(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "internal_error", "unexpected server error"
        )
