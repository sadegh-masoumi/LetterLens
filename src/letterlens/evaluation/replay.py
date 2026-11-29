"""Record/replay caches for embeddings and reranker scores.

In "record" mode the wrapped model runs and every result is stored; in
"replay" mode only stored results are served and a miss raises
`CacheMissError`. CI uses replay: no model download, no API key, no network,
and therefore a deterministic, free eval gate. Any change that alters an
input (prompt text, chunking, the corpus) causes a miss, so the gate cannot
silently pass on stale data: re-record locally and commit the cache.

Vectors are stored as base64 float32 (4 KB per 1024-dim vector, ~3x smaller
than JSON floats).
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from letterlens.llm.cache import CacheMissError

Mode = Literal["record", "replay"]


def _key(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _pack(vec: list[float]) -> str:
    return base64.b64encode(np.asarray(vec, dtype=np.float32).tobytes()).decode("ascii")


def _unpack(s: str) -> list[float]:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32).astype(float).tolist()


class KVCache:
    """A JSON dict on disk. Small enough for our caches (few MB); sorted for clean diffs."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = (
            json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        )
        self.dirty = False
        self.touched: set[str] = set()

    def get(self, key: str) -> Any:
        self.touched.add(key)
        return self.data.get(key)

    def put(self, key: str, value: Any) -> None:
        self.touched.add(key)
        self.data[key] = value
        self.dirty = True

    def prune(self) -> int:
        """Drop keys not used by this process (keeps a committed cache exact)."""
        stale = [k for k in self.data if k not in self.touched]
        for k in stale:
            del self.data[k]
        self.dirty = self.dirty or bool(stale)
        return len(stale)

    def save(self) -> None:
        if self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, sort_keys=True, indent=0), encoding="utf-8")
            self.dirty = False


class CachingEmbedder:
    """Wraps an Embedder; same interface. `inner` may be None in replay mode."""

    def __init__(
        self,
        inner: Any,
        cache: KVCache,
        *,
        model_name: str,
        dims: int = 1024,
        mode: Mode = "record",
    ) -> None:
        self.inner = inner
        self.cache = cache
        self.model_name = model_name
        self.dims = dims
        self.mode = mode

    async def _many(self, kind: str, texts: list[str]) -> list[list[float]]:
        keys = [_key(kind, self.model_name, t) for t in texts]
        missing = [i for i, k in enumerate(keys) if self.cache.get(k) is None]
        if missing:
            if self.mode == "replay" or self.inner is None:
                raise CacheMissError(
                    f"{len(missing)} {kind} embedding(s) of {self.model_name} not cached"
                )
            todo = [texts[i] for i in missing]
            fresh = await (
                self.inner.embed_documents(todo)
                if kind == "doc"
                else self.inner.embed_queries(todo)
            )
            for i, vec in zip(missing, fresh, strict=True):
                self.cache.put(keys[i], _pack(vec))
        return [_unpack(self.cache.get(k)) for k in keys]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._many("doc", texts)

    async def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return await self._many("query", texts)

    async def embed_query(self, text: str) -> list[float]:
        return (await self._many("query", [text]))[0]


class CachingReranker:
    def __init__(
        self, inner: Any, cache: KVCache, *, model_name: str, mode: Mode = "record"
    ) -> None:
        self.inner = inner
        self.cache = cache
        self.model_name = model_name
        self.mode = mode

    async def score(self, query: str, passages: list[str]) -> list[float]:
        keys = [_key("rerank", self.model_name, query, p) for p in passages]
        missing = [i for i, k in enumerate(keys) if self.cache.get(k) is None]
        if missing:
            if self.mode == "replay" or self.inner is None:
                raise CacheMissError(f"{len(missing)} reranker score(s) not cached")
            fresh = await self.inner.score(query, [passages[i] for i in missing])
            for i, s in zip(missing, fresh, strict=True):
                self.cache.put(keys[i], float(s))
        return [float(self.cache.get(k)) for k in keys]
