"""`POST /letters/extract`: upload a PDF letter, get a `Brief` and a `letter_id` back."""

from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel

from letterlens.api.deps import get_letter_store, get_llm_client, get_user_id
from letterlens.config import get_settings
from letterlens.ingestion.pdf import pdf_text
from letterlens.letters.extraction import PROMPT_NAME, PROMPT_VERSION, extract_brief
from letterlens.letters.models import Brief
from letterlens.letters.store import LetterStore
from letterlens.llm.client import LLMClient
from letterlens.observability.tracing import tracing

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
    letter_id: uuid.UUID
    brief: Brief
    meta: ExtractionMeta


@router.post("/extract", response_model=ExtractionResponse)
async def extract(
    file: Annotated[UploadFile, File(description="The letter as PDF (text layer required)")],
    user_id: Annotated[str, Depends(get_user_id)],
    client: Annotated[LLMClient, Depends(get_llm_client)],
    letters: Annotated[LetterStore, Depends(get_letter_store)],
) -> ExtractionResponse:
    s = get_settings()
    limit = s.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"file larger than {s.max_upload_mb} MB"
        )

    tracing.update_current(input={"filename": file.filename, "bytes": len(data)})
    with tracing.observation("pdf_to_text") as span:
        text = pdf_text(data, max_pages=s.max_pdf_pages)  # PdfError -> 422 (see errors.py)
        span.update(output={"chars": len(text)})
    result = await extract_brief(client, text)
    letter_id = letters.save(
        owner=user_id, filename=file.filename or "letter.pdf", text=text, brief=result.output
    )
    u = result.usage
    tracing.update_current(
        output={"letter_id": str(letter_id), "brief": result.output.model_dump(mode="json")}
    )
    return ExtractionResponse(
        letter_id=letter_id,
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
