"""The protection every paid API call goes through (chat *and* embeddings).

`CallGuard.call(fn)` adds, in order:

1. **budget guard**: refuse if today's tokens >= DAILY_TOKEN_BUDGET;
2. **concurrency limit + requests-per-minute pacing** (free-tier rate limits);
3. **retry with exponential backoff + jitter** for transient errors only;
4. **usage logging**: tokens, cost, latency, attempts -> UsageStore.

`LLMClient` (chat) and `GeminiEmbedder` (embeddings) both own one guard, so
there is exactly one retry/budget policy in the code base.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import Literal

from pydantic_ai import (
    ModelAPIError,
    ModelConnectionError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelServerError,
    ModelUnavailableError,
)

from letterlens.config import Settings
from letterlens.llm.pricing import PriceTable
from letterlens.llm.usage import BudgetExceededError, UsageRecord, UsageStore

log = logging.getLogger(__name__)

Provider = Literal["gemini", "ollama"]

# A 429 "quota exceeded" covers per-minute AND per-day quotas. If the provider
# says the quota frees up within this many seconds, it is a rate limit in
# disguise and worth waiting for; a daily cap ("retry in 11h") fails fast.
SHORT_QUOTA_WAIT_S = 300.0

# Transient failures worth retrying. Auth errors, unknown models, exhausted
# daily quotas and invalid requests are *not* retried: waiting will not help.
RETRYABLE: tuple[type[Exception], ...] = (
    ModelRateLimitError,  # HTTP 429 (per-minute limit)
    ModelServerError,  # HTTP 5xx
    ModelUnavailableError,  # 503 / overloaded
    ModelConnectionError,  # network problems and timeouts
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


class CallGuard:
    def __init__(
        self,
        settings: Settings,
        usage_store: UsageStore,
        *,
        provider: Provider,
        model_id: str,
        prices: PriceTable | None = None,
        sleep: Callable[[float], object] | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.model_id = model_id
        self._usage = usage_store
        self._prices = prices or PriceTable.from_file(settings.llm_prices_file)
        self._semaphore = asyncio.Semaphore(settings.llm_max_concurrency)
        self._pacer = RequestPacer(settings.gemini_rpm if provider == "gemini" else 0)
        self._sleep = sleep or asyncio.sleep

    def check_budget(self) -> None:
        used = self._usage.tokens_used_today()
        if used >= self.settings.daily_token_budget:
            raise BudgetExceededError(
                f"daily token budget exhausted ({used} >= {self.settings.daily_token_budget})"
            )

    async def call[R](
        self, fn: Callable[[], Awaitable[R]], *, purpose: str, prompt_tag: str
    ) -> tuple[R, int, int]:
        """Run `fn` under budget/concurrency/pacing/retry. Returns (result, latency_ms, attempts).

        Latency covers the successful request only, not queueing or backoff sleeps.
        """
        self.check_budget()
        attempt = 0
        started = time.monotonic()
        while True:
            attempt += 1
            try:
                async with self._semaphore:
                    await self._pacer.wait()
                    call_started = time.monotonic()
                    result = await fn()
                    return result, int((time.monotonic() - call_started) * 1000), attempt
            except ModelQuotaExceededError as exc:
                wait = exc.retry_after
                if (
                    wait is None
                    or wait > SHORT_QUOTA_WAIT_S
                    or attempt > self.settings.llm_max_retries
                ):
                    self._record_error(purpose, prompt_tag, started, attempt)
                    raise
                log.warning("short quota window (retry in %.0fs), attempt %d", wait, attempt)
                pending = self._sleep(wait + 1)
                if asyncio.iscoroutine(pending):
                    await pending
            except RETRYABLE as exc:
                if attempt > self.settings.llm_max_retries:
                    self._record_error(purpose, prompt_tag, started, attempt)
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
                pending = self._sleep(delay)
                if asyncio.iscoroutine(pending):
                    await pending
            except ModelAPIError:
                self._record_error(purpose, prompt_tag, started, attempt)
                raise

    def record(
        self,
        *,
        purpose: str,
        prompt_tag: str,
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
            prompt_tag=prompt_tag,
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

    def _record_error(self, purpose: str, prompt_tag: str, started: float, attempts: int) -> None:
        self._usage.record(
            UsageRecord(
                provider=self.provider,
                model=self.model_id,
                purpose=purpose,
                prompt_tag=prompt_tag,
                input_tokens=0,
                output_tokens=0,
                cost_usd=None,
                latency_ms=int((time.monotonic() - started) * 1000),
                cached=False,
                attempts=attempts,
                status="error",
            )
        )
