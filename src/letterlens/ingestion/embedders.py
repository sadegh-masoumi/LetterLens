"""Embedders: text -> vector. One interface, two implementations.

An embedding model maps text to a point in a high-dimensional space so that
texts with similar *meaning* end up close together (cosine similarity),
even across languages and without shared words. That is what lets the
English or Persian question find the German § 162 AO.

* `LocalEmbedder`: BAAI/bge-m3 via sentence-transformers on Apple `mps`
  (falls back to CPU). Multilingual, 1024 dimensions, nothing leaves the machine.
* `GeminiEmbedder`: `gemini-embedding-001` via Pydantic AI, reduced to 1024
  dimensions (Matryoshka representation: the first N dimensions are a usable
  embedding on their own). Calls go through `CallGuard` (budget, retry, usage).

Documents and queries are embedded differently where the model supports it:
Gemini gets task type RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY. bge-m3 needs no
query instruction.

Embeddings from different models live in different vector spaces and must
never be mixed in one index; the `indexes` table enforces that.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import Any, Literal, Protocol

from letterlens.config import Settings
from letterlens.llm.guard import CallGuard
from letterlens.llm.usage import UsageStore

log = logging.getLogger(__name__)

# The local models are public. Never send a (possibly stale) Hugging Face token
# that happens to be stored on the machine: an expired one makes downloads fail.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

EmbedderKind = Literal["local", "gemini"]


class Embedder(Protocol):
    model_name: str
    dims: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...
    async def embed_queries(self, texts: list[str]) -> list[list[float]]: ...


def resolve_device(wanted: str) -> str:
    import torch  # noqa: PLC0415 - heavy import, only when a local model is used

    if wanted == "mps" and torch.backends.mps.is_available():
        return "mps"
    if wanted == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


class LocalEmbedder:
    def __init__(self, model_name: str, *, device: str, dims: int, batch_size: int = 16) -> None:
        self.model_name = model_name
        self.dims = dims
        self._device_wanted = device
        self._batch_size = batch_size
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer  # noqa: PLC0415

                device = resolve_device(self._device_wanted)
                log.info("loading %s on %s", self.model_name, device)
                model = SentenceTransformer(self.model_name, device=device)
                model.max_seq_length = 1024  # our chunks are far shorter; saves memory
                actual = model.get_embedding_dimension()
                if actual != self.dims:
                    raise ValueError(f"{self.model_name} has {actual} dims, expected {self.dims}")
                self._model = model
            return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._load().encode(
            texts, batch_size=self._batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return [v.tolist() for v in vectors]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # The model runs on the GPU/CPU and blocks: keep it off the event loop.
        return await asyncio.to_thread(self._encode, texts)

    async def embed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._encode, [text]))[0]

    async def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode, texts)  # bge-m3: same encoding as docs


def estimate_tokens(texts: list[str]) -> int:
    return sum(len(t) for t in texts) // 4 + len(texts)


class GeminiEmbedder:
    BATCH = 50  # texts per request (the API accepts up to 100)

    def __init__(
        self,
        settings: Settings,
        usage_store: UsageStore,
        *,
        embedder: Any = None,  # a pydantic_ai Embedder; injected in tests
    ) -> None:
        self.model_name = settings.embed_model_gemini
        self.dims = settings.embed_dims
        self.guard = CallGuard(settings, usage_store, provider="gemini", model_id=self.model_name)
        self._settings = settings
        self._embedder = embedder

    def _client(self) -> Any:
        if self._embedder is None:
            from pydantic_ai import Embedder as PAEmbedder  # noqa: PLC0415
            from pydantic_ai.embeddings.google import GoogleEmbeddingModel  # noqa: PLC0415
            from pydantic_ai.providers.google import GoogleProvider  # noqa: PLC0415

            from letterlens.llm.client import LLMConfigError  # noqa: PLC0415

            key = self._settings.google_api_key
            if key is None:
                raise LLMConfigError("GOOGLE_API_KEY is not set")
            model = GoogleEmbeddingModel(
                self.model_name, provider=GoogleProvider(api_key=key.get_secret_value())
            )
            self._embedder = PAEmbedder(model, settings={"dimensions": self.dims})
        return self._embedder

    async def _embed(self, texts: list[str], kind: Literal["document", "query"]) -> Any:
        client = self._client()
        fn = client.embed_documents if kind == "document" else client.embed_query
        result, latency_ms, attempts = await self.guard.call(
            lambda: fn(texts), purpose=f"embed_{kind}", prompt_tag="-"
        )
        self.guard.record(
            purpose=f"embed_{kind}",
            prompt_tag="-",
            # The Gemini embedding API does not report token counts. Without a
            # number, embeddings would never count against the daily budget, so we
            # fall back to an *estimate* (~4 characters per German token).
            input_tokens=result.usage.input_tokens or estimate_tokens(texts),
            output_tokens=0,
            latency_ms=latency_ms,
            cached=False,
            attempts=attempts,
        )
        return result.embeddings

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            out.extend(list(map(list, await self._embed(texts[i : i + self.BATCH], "document"))))
        return out

    async def embed_query(self, text: str) -> list[float]:
        return list((await self._embed([text], "query"))[0])

    async def embed_queries(self, texts: list[str]) -> list[list[float]]:
        """Many queries in few requests (eval runs embed ~200 queries at once)."""
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            out.extend(list(map(list, await self._embed(texts[i : i + self.BATCH], "query"))))
        return out


def make_embedder(
    settings: Settings, usage_store: UsageStore, kind: EmbedderKind | None = None
) -> Embedder:
    kind = kind or settings.embedder
    if settings.offline_mode:
        kind = "local"
    if kind == "gemini":
        return GeminiEmbedder(settings, usage_store)
    return LocalEmbedder(
        settings.embed_model_local,
        device=settings.torch_device,
        dims=settings.embed_dims,
        batch_size=settings.embed_batch_size,
    )
