"""On-disk cache for LLM responses.

Key = sha256(model, prompt tag, prompt text hash, output schema, input).
Including the prompt *text* hash (not only the version tag) means an edited
prompt file never serves stale answers, even if someone forgot to bump the
version. Including the output schema means changing the `Brief` model also
invalidates old entries.

Each entry stores the parsed output as JSON plus the original token usage and
latency, so eval reports can show the real cost of a run even when it was
served from cache.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class CacheMissError(RuntimeError):
    """Replay/cache-only mode needed a result that was never recorded."""


@dataclass(frozen=True)
class CacheEntry:
    output: Any  # JSON-compatible
    input_tokens: int
    output_tokens: int
    latency_ms: int


def cache_key(*, model: str, prompt_tag: str, prompt_sha: str, schema: str, user_input: str) -> str:
    h = hashlib.sha256()
    for part in (model, prompt_tag, prompt_sha, schema, user_input):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")  # separator: ("ab","c") must not equal ("a","bc")
    return h.hexdigest()


class ResponseCache:
    def __init__(self, directory: Path) -> None:
        self._dir = directory
        self.touched: set[str] = set()  # keys read or written in this process

    def _path(self, key: str) -> Path:
        return self._dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> CacheEntry | None:
        self.touched.add(key)
        path = self._path(key)
        if not path.is_file():
            return None
        return CacheEntry(**json.loads(path.read_text(encoding="utf-8")))

    def put(self, key: str, entry: CacheEntry) -> None:
        self.touched.add(key)
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(entry), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)  # atomic: a crash never leaves a half-written entry

    def prune(self) -> int:
        """Delete entries not used by this process (keeps a committed cache exact)."""
        removed = 0
        for path in self._dir.glob("*/*.json"):
            if path.stem not in self.touched:
                path.unlink()
                removed += 1
        return removed
