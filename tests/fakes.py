"""Offline stand-ins for LLMs (Pydantic AI FunctionModel) shared by tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic_ai import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from letterlens.config import Settings
from letterlens.llm.cache import ResponseCache
from letterlens.llm.client import LLMClient
from letterlens.llm.pricing import Price, PriceTable
from letterlens.llm.usage import InMemoryUsageStore

REFERENCE_BRIEF: dict[str, Any] = {
    "absender": "Finanzamt Mainz",
    "datum": "2026-11-17",
    "frist": "2026-12-15",
    "aktion": "Belege einreichen",
    "aktion_typ": "unterlagen_einreichen",
    "betrag": None,
    "aktenzeichen": "26/221/51875",
}


def fake_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "llm_provider": "gemini",
        "llm_model_dev": "test-model",
        "google_api_key": "not-a-real-key",
        "gemini_rpm": 0,
        "llm_backoff_base_s": 0.01,
        "llm_max_retries": 2,
        "llm_cache_dir": tmp_path / "cache",
        "daily_token_budget": 1_000_000,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


class ScriptedModel:
    """A FunctionModel whose behaviour per call is scripted: a dict -> JSON answer,
    an exception -> raised. Counts calls so tests can assert on retries and cache hits."""

    def __init__(self, *steps: dict[str, Any] | Exception) -> None:
        self.steps = list(steps)
        self.calls = 0

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        return ModelResponse(parts=[TextPart(json.dumps(step))])

    def model(self) -> FunctionModel:
        return FunctionModel(self, model_name="test-model")


def make_client(
    tmp_path: Path,
    scripted: ScriptedModel,
    *,
    cache: bool = False,
    store: InMemoryUsageStore | None = None,
    sleeps: list[float] | None = None,
    **settings_overrides: Any,
) -> LLMClient:
    s = fake_settings(tmp_path, **settings_overrides)
    model_factory: Callable[[], FunctionModel] = scripted.model
    return LLMClient(
        s,
        store if store is not None else InMemoryUsageStore(),
        cache=ResponseCache(s.llm_cache_dir) if cache else None,
        prices=PriceTable({"test-model": Price(Decimal("1.00"), Decimal("2.00"))}),
        model_factory=model_factory,
        sleep=(sleeps.append if sleeps is not None else None),
    )


class FakeEmbedder:
    """Deterministic bag-of-words embedder (hashing trick), 1024 dims, no model download.

    Texts sharing words get similar vectors, so retrieval tests are meaningful.
    """

    model_name = "fake-embedder"
    dims = 1024

    def _vec(self, text: str) -> list[float]:
        import hashlib
        import math
        import re

        v = [0.0] * self.dims
        for word in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            v[h % self.dims] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    async def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class KeywordReranker:
    """Scores passages by word overlap with the query (stands in for the cross-encoder)."""

    model_name = "keyword-reranker"

    async def score(self, query: str, passages: list[str]) -> list[float]:
        import re

        q = set(re.findall(r"\w+", query.lower()))
        return [len(q & set(re.findall(r"\w+", p.lower()))) / (len(q) or 1) for p in passages]


# --- Phase 5: in-memory security services for API tests (no DB) ---------------


class FakeChunkStore:
    """Every chunk is public unless listed in `owners`."""

    def __init__(self, owners: dict[int, str] | None = None) -> None:
        self.owners = owners or {}

    def visible_owners(self, chunk_ids: list[int], *, user_id: str) -> dict[int, str]:
        out = {}
        for cid in chunk_ids:
            owner = self.owners.get(cid, "public")
            if owner in ("public", user_id):
                out[cid] = owner
        return out


def override_security(app: Any, chunks: Any = None) -> tuple[Any, Any]:
    """Replace vault, audit log and chunk store with in-memory versions."""
    from letterlens.api.deps import get_audit_log, get_chunk_store, get_pii_vault
    from letterlens.security.audit import InMemoryAuditLog
    from letterlens.security.vault import InMemoryPiiVault

    vault, audit = InMemoryPiiVault("de_core_news_sm"), InMemoryAuditLog()
    store = chunks if chunks is not None else FakeChunkStore()
    app.dependency_overrides[get_pii_vault] = lambda: vault
    app.dependency_overrides[get_audit_log] = lambda: audit
    app.dependency_overrides[get_chunk_store] = lambda: store
    return vault, audit
