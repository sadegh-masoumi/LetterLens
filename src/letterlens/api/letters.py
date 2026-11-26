"""`POST /letters/extract`: upload a PDF letter, get a `Brief` back."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from pydantic import BaseModel

from letterlens.config import get_settings
from letterlens.ingestion.pdf import pdf_text
from letterlens.letters.extraction import PROMPT_NAME, PROMPT_VERSION, extract_brief
from letterlens.letters.models import Brief
from letterlens.llm.cache import ResponseCache
from letterlens.llm.client import LLMClient
from letterlens.llm.usage import PostgresUsageStore

router = APIRouter(prefix="/letters", tags=["letters"])


class ExtractionMeta(BaseModel):
    provider: str
    model: str
    prompt: str
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None
    latency_ms: int
    cached: bool


class ExtractionResponse(BaseModel):
    brief: Brief
    meta: ExtractionMeta


def get_llm_client(request: Request) -> LLMClient:
    """One client per app process, created on first use.

    Lazy creation means the API still starts (and /health works) when no API
    key or model ID is configured; the extract call then fails with a clear 503.
    """
    client: LLMClient | None = getattr(request.app.state, "llm_client", None)
    if client is None:
        s = get_settings()
        client = LLMClient(
            s,
            PostgresUsageStore(s.database_url),
            cache=ResponseCache(s.llm_cache_dir) if s.llm_cache_enabled else None,
        )
        request.app.state.llm_client = client
    return client


@router.post("/extract", response_model=ExtractionResponse)
async def extract(
    file: Annotated[UploadFile, File(description="The letter as PDF (text layer required)")],
    client: Annotated[LLMClient, Depends(get_llm_client)],
) -> ExtractionResponse:
    s = get_settings()
    limit = s.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"file larger than {s.max_upload_mb} MB"
        )

    text = pdf_text(data, max_pages=s.max_pdf_pages)  # PdfError -> 422 (see errors.py)
    result = await extract_brief(client, text)
    u = result.usage
    return ExtractionResponse(
        brief=result.output,
        meta=ExtractionMeta(
            provider=u.provider,
            model=u.model,
            prompt=f"{PROMPT_NAME}.v{PROMPT_VERSION}",
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cost_usd=u.cost_usd,
            latency_ms=u.latency_ms,
            cached=u.cached,
        ),
    )
