"""Load versioned prompt files from `prompts/`.

A prompt lives in `prompts/<name>.v<N>.md`. Code asks for a name and a
version; the version is part of the LLM cache key and of every usage log
line, so a changed prompt can never silently reuse old cached answers.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


@dataclass(frozen=True)
class Prompt:
    name: str
    version: int
    text: str

    @property
    def tag(self) -> str:
        """Short identifier for logs and traces, e.g. `extract_letter.v1`."""
        return f"{self.name}.v{self.version}"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def load_prompt(name: str, version: int, prompts_dir: Path = PROMPTS_DIR) -> Prompt:
    path = prompts_dir / f"{name}.v{version}.md"
    if not path.is_file():
        raise FileNotFoundError(f"prompt {name!r} version {version} not found at {path}")
    return Prompt(name=name, version=version, text=path.read_text(encoding="utf-8").strip())
