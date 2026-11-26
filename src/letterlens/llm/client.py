"""The one place where the application talks to an LLM.

Every paid call goes through `LLMClient.run_structured`, which adds, in order:

1. **budget guard**: refuse the call if today's tokens >= DAILY_TOKEN_BUDGET;
2. **cache lookup**: (model, prompt, schema, input) -> stored answer, if enabled;
3. **concurrency limit + requests-per-minute pacing** (free-tier rate limits);
4. **retry with exponential backoff + jitter** for transient errors only;
5. **usage logging**: tokens, cost, latency, attempts -> UsageStore.

Pydantic AI does the actual request and validates the answer against our
Pydantic model (structured output). We keep retries in *this* layer and turn
off the SDK's own retries, so there is exactly one retry policy to reason about.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeVar

from pydantic import BaseModel, TypeAdapter
from pydantic_ai import (
    Agent,
    ModelAPIError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelServerError,
    ModelSettings,
    ModelUnavailableError,
    NativeOutput,
)
from pydantic_ai.models import Model

from letterlens.config import Settings
from letterlens.llm.cache import CacheEntry, ResponseCache, cache_key
from letterlens.llm.pricing import PriceTable
from letterlens.llm.usage import BudgetExceededError, UsageRecord, UsageStore
from letterlens.prompts import Prompt

# Pydantic AI prints an advertising banner on first use; keep logs clean.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
Provider = Literal["gemini", "ollama"]
Role = Literal["dev", "eval"]

# Transient failures worth retrying. Auth errors, unknown models, exhausted
# daily quotas and invalid requests are *not* retried: waiting will not help.
RETRYABLE: tuple[type[Exception], ...] = (
    ModelRateLimitError,  # HTTP 429 (per-minute limit)
    ModelServerError,  # HTTP 5xx
    ModelUnavailableError,  # 503 / overloaded
    ModelConnectionError,  # network problems and timeouts
)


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


class RequestPacer:
    """Spaces request *starts* at least 60/rpm seconds apart (rpm=0: no pacing).

    A token bucket would allow short bursts; for a free tier with a small,
    unknown limit, strict spacing is simpler and safer.
    """

    def __init__(self, rpm: int) -> None:
        self._interval = 60.0 / rpm if rpm > 0 else 0.0
        self._next_start = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        if self._interval == 0:
            return
        async with self._lock:
            now = time.monotonic()
            delay = self._next_start - now
            if delay > 0:
                await asyncio.sleep(delay)
            self._next_start = max(now, self._next_start) + self._interval


def backoff_delay(attempt: int, base_s: float, retry_after: float | None = None) -> float:
    """Exponential backoff with full jitter: random(0, base * 2^(attempt-1)).

    If the provider told us how long to wait (Retry-After), we respect it.
    Jitter spreads out retries from parallel workers so they do not hit the
    API again at the same instant ("thundering herd").
    """
    if retry_after is not None and retry_after > 0:
        return retry_after
    return random.uniform(0, base_s * 2 ** (attempt - 1))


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
        self._usage = usage_store
        self._cache = cache
        self._prices = prices or PriceTable.from_file(settings.llm_prices_file)
        self._semaphore = asyncio.Semaphore(settings.llm_max_concurrency)
        self._pacer = RequestPacer(settings.gemini_rpm if self.provider == "gemini" else 0)
        self._sleep = sleep or asyncio.sleep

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
            rec = self._record(
                prompt,
                purpose,
                input_tokens=hit.input_tokens,
                output_tokens=hit.output_tokens,
                latency_ms=hit.latency_ms,
                cached=True,
                attempts=0,
            )
            return LLMResult(output_type.model_validate(hit.output), rec)

        used = self._usage.tokens_used_today()
        if used >= self.settings.daily_token_budget:
            raise BudgetExceededError(
                f"daily token budget exhausted ({used} >= {self.settings.daily_token_budget})"
            )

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

        attempt = 0
        started = time.monotonic()
        while True:
            attempt += 1
            try:
                async with self._semaphore:
                    await self._pacer.wait()
                    # Latency = the model call only, without time spent queueing
                    # for the semaphore/pacer or sleeping between retries.
                    call_started = time.monotonic()
                    result = await agent.run(user_input)
                    latency_ms = int((time.monotonic() - call_started) * 1000)
                break
            except RETRYABLE as exc:
                if attempt > self.settings.llm_max_retries:
                    self._record_error(prompt, purpose, started, attempt)
                    raise
                delay = backoff_delay(
                    attempt, self.settings.llm_backoff_base_s, getattr(exc, "retry_after", None)
                )
                log.warning(
                    "llm transient error (%s), attempt %d, retrying in %.1fs",
                    type(exc).__name__,
                    attempt,
                    delay,
                )
                await self._maybe_await(self._sleep(delay))
            except ModelAPIError:
                self._record_error(prompt, purpose, started, attempt)
                raise

        u = result.usage
        output: T = result.output
        rec = self._record(
            prompt,
            purpose,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            latency_ms=latency_ms,
            cached=False,
            attempts=attempt,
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

    @staticmethod
    async def _maybe_await(value: object) -> None:
        if asyncio.iscoroutine(value):
            await value

    def _record(
        self,
        prompt: Prompt,
        purpose: str,
        *,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        cached: bool,
        attempts: int,
    ) -> UsageRecord:
        rec = UsageRecord(
            provider=self.provider,
            model=self.model_id,
            purpose=purpose,
            prompt_tag=prompt.tag,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=self._prices.cost_usd(self.model_id, input_tokens, output_tokens),
            latency_ms=latency_ms,
            cached=cached,
            attempts=attempts,
            status="ok",
        )
        if not cached:
            # Cache hits cost nothing today, so they are not written to the budget table.
            self._usage.record(rec)
        log.info(
            "llm_call provider=%s model=%s purpose=%s prompt=%s in=%d out=%d cost_usd=%s "
            "latency_ms=%d cached=%s attempts=%d",
            rec.provider,
            rec.model,
            rec.purpose,
            rec.prompt_tag,
            rec.input_tokens,
            rec.output_tokens,
            rec.cost_usd,
            rec.latency_ms,
            rec.cached,
            rec.attempts,
        )
        return rec

    def _record_error(self, prompt: Prompt, purpose: str, started: float, attempts: int) -> None:
        self._usage.record(
            UsageRecord(
                provider=self.provider,
                model=self.model_id,
                purpose=purpose,
                prompt_tag=prompt.tag,
                input_tokens=0,
                output_tokens=0,
                cost_usd=None,
                latency_ms=int((time.monotonic() - started) * 1000),
                cached=False,
                attempts=attempts,
                status="error",
            )
        )
