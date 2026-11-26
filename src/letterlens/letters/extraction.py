"""Letter text -> `Brief` via the shared LLM client."""

from __future__ import annotations

from letterlens.letters.models import Brief
from letterlens.llm.client import LLMClient, LLMResult
from letterlens.prompts import load_prompt

PROMPT_NAME = "extract_letter"
PROMPT_VERSION = 1
# Letters are short; this cap protects the token budget from huge uploads.
MAX_LETTER_CHARS = 30_000


def wrap_letter(text: str) -> str:
    """Put the document inside clear delimiters (a first, simple form of 'spotlighting').

    The prompt tells the model that everything between the markers is data.
    Phase 5 hardens this (sanitising, quarantining injected paragraphs).
    """
    return f"<<<LETTER\n{text[:MAX_LETTER_CHARS]}\nLETTER>>>"


async def extract_brief(client: LLMClient, letter_text: str) -> LLMResult[Brief]:
    prompt = load_prompt(PROMPT_NAME, PROMPT_VERSION)
    return await client.run_structured(prompt, wrap_letter(letter_text), Brief, purpose=PROMPT_NAME)
