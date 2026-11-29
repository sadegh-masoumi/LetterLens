"""FastAPI dependencies: who is calling, and the shared service objects.

Services are created lazily on first use and kept on `app.state`, so the API
starts (and /health works) without API keys or model downloads, and the heavy
local models are loaded once per process. Tests replace them with
`app.dependency_overrides`.
"""

from __future__ import annotations

import re
from typing import Annotated, Any

from fastapi import Header, HTTPException, Request, status

from letterlens.config import get_settings
from letterlens.ingestion.embedders import EmbedderKind, make_embedder
from letterlens.ingestion.store import ChunkStore
from letterlens.letters.store import LetterStore, PostgresLetterStore
from letterlens.llm.cache import ResponseCache
from letterlens.llm.client import LLMClient
from letterlens.llm.usage import PostgresUsageStore
from letterlens.retrieval.reranker import CrossEncoderReranker
from letterlens.retrieval.retriever import HybridRetriever, RetrieverConfig
from letterlens.security.audit import AuditLog, PostgresAuditLog
from letterlens.security.vault import PiiVault, PostgresPiiVault

_USER_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def get_user_id(
    x_user_id: Annotated[str | None, Header(description="Demo identity (see README)")] = None,
) -> str:
    """Spec non-goal: no real auth. A header identifies the user; isolation is enforced in SQL."""
    if x_user_id is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "X-User-Id header required")
    if not _USER_ID.match(x_user_id) or x_user_id == "public":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "invalid X-User-Id")
    return x_user_id


def _cached(request: Request, name: str, factory: Any) -> Any:
    obj = getattr(request.app.state, name, None)
    if obj is None:
        obj = factory()
        setattr(request.app.state, name, obj)
    return obj


def get_llm_client(request: Request) -> LLMClient:
    def make() -> LLMClient:
        s = get_settings()
        return LLMClient(
            s,
            PostgresUsageStore(s.database_url),
            cache=ResponseCache(s.llm_cache_dir) if s.llm_cache_enabled else None,
        )

    return _cached(request, "llm_client", make)


def get_letter_store(request: Request) -> LetterStore:
    return _cached(
        request, "letter_store", lambda: PostgresLetterStore(get_settings().database_url)
    )


def get_pii_vault(request: Request) -> PiiVault:
    s = get_settings()
    return _cached(
        request, "pii_vault", lambda: PostgresPiiVault(s.database_url, s.pii_spacy_model)
    )


def get_audit_log(request: Request) -> AuditLog:
    return _cached(request, "audit_log", lambda: PostgresAuditLog(get_settings().database_url))


def get_chunk_store(request: Request) -> ChunkStore:
    return _cached(request, "chunk_store", lambda: ChunkStore(get_settings().database_url))


def get_retriever(request: Request) -> HybridRetriever:
    def make() -> HybridRetriever:
        s = get_settings()
        store = get_chunk_store(request)
        info = store.index_info(s.default_index)
        if info is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                f"index {s.default_index!r} does not exist; run `make ingest`",
            )
        kind: EmbedderKind = "gemini" if info[1] == s.embed_model_gemini else "local"
        return HybridRetriever(
            store,
            make_embedder(s, PostgresUsageStore(s.database_url), kind),
            CrossEncoderReranker(s.rerank_model, device=s.torch_device)
            if s.rerank_enabled
            else None,
            RetrieverConfig(
                index=s.default_index,
                k_vector=s.retrieval_k_vector,
                k_fts=s.retrieval_k_fts,
                rrf_k=s.rrf_k,
                rerank=s.rerank_enabled,
                rerank_candidates=s.rerank_candidates,
                top_n=s.rerank_top_n,
            ),
        )

    return _cached(request, "retriever", make)
