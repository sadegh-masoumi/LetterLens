"""Cross-encoder re-ranking.

The first-stage searches are *bi-encoders* (vector) or keyword matches: query
and chunk are processed separately, which is fast enough for the whole index
but coarse. A *cross-encoder* reads query and chunk together in one forward
pass and outputs a relevance score; much more accurate, but too slow for
thousands of chunks. So: retrieve ~20 candidates cheaply, re-rank them with
the cross-encoder, keep the top 4.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import Any, Protocol

from letterlens.ingestion.embedders import resolve_device

log = logging.getLogger(__name__)
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")


class Reranker(Protocol):
    model_name: str

    async def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, *, device: str) -> None:
        self.model_name = model_name
        self._device_wanted = device
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder  # noqa: PLC0415

                device = resolve_device(self._device_wanted)
                log.info("loading %s on %s", self.model_name, device)
                self._model = CrossEncoder(self.model_name, device=device, max_length=512)
            return self._model

    def _predict(self, query: str, passages: list[str]) -> list[float]:
        scores = self._load().predict([(query, p) for p in passages], show_progress_bar=False)
        return [float(s) for s in scores]

    async def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return await asyncio.to_thread(self._predict, query, passages)
