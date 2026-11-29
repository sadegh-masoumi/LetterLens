"""`POST /letters/extract`: upload a PDF letter, get a `Brief` and a `letter_id` back.

Phase 5 path: size check -> visible text only -> PII masked with the user's vault
-> injected paragraphs quarantined -> extraction on the masked text. The stored
letter and brief hold tokens only; the response restores real values for the owner.
"""

from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel

from letterlens.api.deps import (
    get_audit_log,
    get_letter_store,
    get_llm_client,
    get_pii_vault,
    get_user_id,
)
from letterlens.config import get_settings
from letterlens.guardrails.pii import restore_obj
from letterlens.guardrails.pipeline import check_pdf
from letterlens.letters.extraction import PROMPT_NAME, PROMPT_VERSION, extract_brief
from letterlens.letters.models import Brief
from letterlens.letters.store import LetterStore
from letterlens.llm.client import LLMClient
from letterlens.observability.tracing import tracing
from letterlens.security.audit import AuditEvent, AuditLog, sha256
from letterlens.security.vault import PiiVault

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
    security_notices: list[str] = []


@router.post("/extract", response_model=ExtractionResponse)
async def extract(  # noqa: PLR0917 - FastAPI dependencies
    file: Annotated[UploadFile, File(description="The letter as PDF (text layer required)")],
    user_id: Annotated[str, Depends(get_user_id)],
    client: Annotated[LLMClient, Depends(get_llm_client)],
    letters: Annotated[LetterStore, Depends(get_letter_store)],
    vault: Annotated[PiiVault, Depends(get_pii_vault)],
    audit: Annotated[AuditLog, Depends(get_audit_log)],
) -> ExtractionResponse:
    s = get_settings()
    limit = s.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"file larger than {s.max_upload_mb} MB"
        )

    tracing.update_current(input={"filename": file.filename, "bytes": len(data)})
    with tracing.observation("input_guardrails", as_type="guardrail") as span:
        check = check_pdf(data, s, owner=user_id, vault=vault)  # PdfError -> 422 (errors.py)
        span.update(output={"chars": len(check.text), **check.decisions()})
    notices = check.notices()
    result = await extract_brief(client, check.text)  # the LLM sees masked text only
    letter_id = letters.save(
        owner=user_id,
        filename=file.filename or "letter.pdf",
        text=check.text,
        brief=result.output,
        notices=notices,
    )
    u = result.usage
    # Traces get the masked brief; only the HTTP response carries the real values.
    tracing.update_current(
        output={"letter_id": str(letter_id), "brief": result.output.model_dump(mode="json")}
    )
    audit.record(
        AuditEvent(
            event="letter_extract",
            user_id=user_id,
            outcome="ok",
            model_ids=[u.model],
            prompt_versions=[f"{PROMPT_NAME}.v{PROMPT_VERSION}"],
            input_sha256=sha256(data),
            guardrails=check.decisions(),
        )
    )
    mapping = vault.mapping(user_id)
    brief = Brief.model_validate(restore_obj(result.output.model_dump(mode="json"), mapping))
    return ExtractionResponse(
        letter_id=letter_id,
        brief=brief,
        security_notices=notices,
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
