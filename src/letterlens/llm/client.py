"""The one place where the application talks to a chat LLM.

`LLMClient.run_structured` = response cache + `CallGuard` (budget, pacing,
retry, usage logging; see `guard.py`) + Pydantic AI structured output.

Pydantic AI does the actual request and validates the answer against our
Pydantic model. We turn off the SDK's own retries, so the guard is the only
retry policy to reason about.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeVar

from pydantic import BaseModel, TypeAdapter
from pydantic_ai import Agent, ModelSettings, NativeOutput
from pydantic_ai.models import Model

from letterlens.config import Settings
from letterlens.llm.cache import CacheEntry, ResponseCache, cache_key
from letterlens.llm.guard import (
    RETRYABLE,
    CallGuard,
    Provider,
    RequestPacer,
    backoff_delay,
)
from letterlens.llm.pricing import PriceTable
from letterlens.llm.usage import UsageRecord, UsageStore
from letterlens.prompts import Prompt

# Pydantic AI prints an advertising banner on first use; keep logs clean.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

__all__ = [
    "RETRYABLE",
    "LLMClient",
    "LLMConfigError",
    "LLMResult",
    "RequestPacer",
    "backoff_delay",
    "build_model",
    "model_id_for",
    "resolve_provider",
]

T = TypeVar("T", bound=BaseModel)
Role = Literal["dev", "eval"]


class LLMConfigError(RuntimeError):
    """The configuration does not allow building the requested model."""


@dataclass(frozen=True)
class LLMResult[OutT]:
    output: OutT
    usage: UsageRecord


def resolve_provider(settings: Settings, override: Provider | None = None) -> Provider:
    if settings.offline_mode:
        return "ollama"  # offline mode never talks to a cloud provider
    return override or settings.llm_provider


def model_id_for(settings: Settings, provider: Provider, role: Role) -> str:
    if provider == "ollama":
        model_id = settings.ollama_model
        env = "OLLAMA_MODEL"
    else:
        model_id = settings.llm_model_dev if role == "dev" else settings.llm_model_eval
        env = "LLM_MODEL_DEV" if role == "dev" else "LLM_MODEL_EVAL"
    if not model_id:
        raise LLMConfigError(f"{env} is not set; pick a model ID from the provider's model list")
    return model_id


def build_model(settings: Settings, provider: Provider, model_id: str) -> Model:
    """Create the Pydantic AI model object for a provider (imports are lazy)."""
    if provider == "ollama":
        from pydantic_ai.models.ollama import OllamaModel  # noqa: PLC0415
        from pydantic_ai.providers.ollama import OllamaProvider  # noqa: PLC0415

        return OllamaModel(
            model_id, provider=OllamaProvider(base_url=f"{settings.ollama_host.rstrip('/')}/v1")
        )

    from pydantic_ai.models.google import GoogleModel  # noqa: PLC0415
    from pydantic_ai.providers.google import GoogleProvider  # noqa: PLC0415

    if settings.google_api_key is None:
        raise LLMConfigError("GOOGLE_API_KEY is not set")
    return GoogleModel(
        model_id, provider=GoogleProvider(api_key=settings.google_api_key.get_secret_value())
    )


class LLMClient:
    def __init__(
        self,
        settings: Settings,
        usage_store: UsageStore,
        *,
        provider: Provider | None = None,
        role: Role = "dev",
        cache: ResponseCache | None = None,
        prices: PriceTable | None = None,
        model_factory: Callable[[], Model] | None = None,
        sleep: Callable[[float], object] | None = None,
    ) -> None:
        self.settings = settings
        self.provider: Provider = resolve_provider(settings, provider)
        self.model_id = model_id_for(settings, self.provider, role)
        self._model_factory = model_factory or (
            lambda: build_model(settings, self.provider, self.model_id)
        )
        self._model: Model | None = None
        self._cache = cache
        self.guard = CallGuard(
            settings,
            usage_store,
            provider=self.provider,
            model_id=self.model_id,
            prices=prices,
            sleep=sleep,
        )

    @property
    def model(self) -> Model:
        if self._model is None:
            self._model = self._model_factory()
        return self._model

    async def run_structured(
        self,
        prompt: Prompt,
        user_input: str,
        output_type: type[T],
        *,
        purpose: str,
    ) -> LLMResult[T]:
        """Run `prompt` (instructions) on `user_input` and return a validated `output_type`."""
        schema = json.dumps(output_type.model_json_schema(), sort_keys=True)
        key = cache_key(
            model=self.model_id,
            prompt_tag=prompt.tag,
            prompt_sha=prompt.sha256,
            schema=schema,
            user_input=user_input,
        )

        if self._cache is not None and (hit := self._cache.get(key)) is not None:
            # Report the tokens/cost/latency the call *originally* had (useful for
            # eval reports), but do not count them against today's budget.
            rec = self.guard.record(
                purpose=purpose,
                prompt_tag=prompt.tag,
                input_tokens=hit.input_tokens,
                output_tokens=hit.output_tokens,
                latency_ms=hit.latency_ms,
                cached=True,
                attempts=0,
            )
            return LLMResult(output_type.model_validate(hit.output), rec)

        agent = Agent(
            self.model,
            # NativeOutput = the provider's JSON-schema mode (Gemini response_schema,
            # Ollama response_format). The model is forced to emit JSON matching
            # our Pydantic schema; Pydantic AI validates it and, if validation
            # fails, sends the error back to the model once more (retries=1).
            output_type=NativeOutput(output_type),
            instructions=prompt.text,
            retries=1,
            model_settings=ModelSettings(max_retries=0, timeout=self.settings.llm_timeout_s),
        )

        result, latency_ms, attempts = await self.guard.call(
            lambda: agent.run(user_input), purpose=purpose, prompt_tag=prompt.tag
        )
        u = result.usage
        output: T = result.output
        rec = self.guard.record(
            purpose=purpose,
            prompt_tag=prompt.tag,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            latency_ms=latency_ms,
            cached=False,
            attempts=attempts,
        )
        if self._cache is not None:
            self._cache.put(
                key,
                CacheEntry(
                    output=TypeAdapter(output_type).dump_python(output, mode="json"),
                    input_tokens=u.input_tokens,
                    output_tokens=u.output_tokens,
                    latency_ms=latency_ms,
                ),
            )
        return LLMResult(output, rec)
