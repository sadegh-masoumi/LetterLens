from __future__ import annotations

import asyncio
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic_ai import ModelAuthenticationError, ModelRateLimitError, ModelServerError

from letterlens.letters.models import AktionTyp, Brief
from letterlens.llm.client import (
    LLMConfigError,
    RequestPacer,
    backoff_delay,
    model_id_for,
    resolve_provider,
)
from letterlens.llm.usage import BudgetExceededError, InMemoryUsageStore
from letterlens.prompts import Prompt
from tests.fakes import REFERENCE_BRIEF, ScriptedModel, fake_settings, make_client

PROMPT = Prompt(name="extract_letter", version=1, text="Extract the facts.")


def run(coro):  # small helper: tests stay sync and readable
    return asyncio.run(coro)


def test_returns_validated_output_and_records_usage(tmp_path: Path) -> None:
    store = InMemoryUsageStore()
    client = make_client(tmp_path, ScriptedModel(REFERENCE_BRIEF), store=store)

    result = run(client.run_structured(PROMPT, "letter text", Brief, purpose="extract_letter"))

    assert result.output.frist == date(2026, 12, 15)
    assert result.output.aktion_typ is AktionTyp.UNTERLAGEN_EINREICHEN
    rec = result.usage
    assert rec.model == "test-model" and rec.prompt_tag == "extract_letter.v1"
    assert rec.input_tokens > 0 and rec.output_tokens > 0
    expected_cost = (Decimal(rec.input_tokens) * 1 + Decimal(rec.output_tokens) * 2) / 1_000_000
    assert rec.cost_usd == expected_cost
    assert store.records == [rec]
    assert store.tokens_used_today() == rec.total_tokens


def test_cache_hit_skips_model_and_budget(tmp_path: Path) -> None:
    scripted = ScriptedModel(REFERENCE_BRIEF)
    store = InMemoryUsageStore()
    client = make_client(tmp_path, scripted, cache=True, store=store)

    first = run(client.run_structured(PROMPT, "same input", Brief, purpose="x"))
    second = run(client.run_structured(PROMPT, "same input", Brief, purpose="x"))

    assert scripted.calls == 1
    assert second.output == first.output
    assert second.usage.cached is True
    # Original cost is reported, but only the real call counts against the budget.
    assert second.usage.cost_usd == first.usage.cost_usd
    assert len(store.records) == 1


def test_cache_key_changes_with_prompt_text(tmp_path: Path) -> None:
    scripted = ScriptedModel(REFERENCE_BRIEF)
    client = make_client(tmp_path, scripted, cache=True)
    edited = Prompt(name=PROMPT.name, version=PROMPT.version, text="Edited, same version.")

    run(client.run_structured(PROMPT, "input", Brief, purpose="x"))
    run(client.run_structured(edited, "input", Brief, purpose="x"))

    assert scripted.calls == 2


def test_budget_guard_refuses_before_calling_model(tmp_path: Path) -> None:
    scripted = ScriptedModel(REFERENCE_BRIEF)
    client = make_client(tmp_path, scripted, daily_token_budget=10)
    run(client.run_structured(PROMPT, "a", Brief, purpose="x"))  # uses > 10 tokens

    with pytest.raises(BudgetExceededError):
        run(client.run_structured(PROMPT, "b", Brief, purpose="x"))
    assert scripted.calls == 1


def test_retries_transient_errors_with_backoff(tmp_path: Path) -> None:
    sleeps: list[float] = []
    scripted = ScriptedModel(
        ModelRateLimitError("test-model", "429"),
        ModelServerError("test-model", "500"),
        REFERENCE_BRIEF,
    )
    client = make_client(tmp_path, scripted, sleeps=sleeps, llm_max_retries=3)

    result = run(client.run_structured(PROMPT, "x", Brief, purpose="x"))

    assert scripted.calls == 3
    assert result.usage.attempts == 3
    assert len(sleeps) == 2


def test_gives_up_after_max_retries_and_logs_error(tmp_path: Path) -> None:
    store = InMemoryUsageStore()
    scripted = ScriptedModel(ModelRateLimitError("test-model", "429"))
    client = make_client(tmp_path, scripted, store=store, sleeps=[], llm_max_retries=2)

    with pytest.raises(ModelRateLimitError):
        run(client.run_structured(PROMPT, "x", Brief, purpose="x"))
    assert scripted.calls == 3  # first try + 2 retries
    assert store.records[-1].status == "error"


def test_does_not_retry_auth_errors(tmp_path: Path) -> None:
    scripted = ScriptedModel(ModelAuthenticationError("test-model", "bad key"))
    client = make_client(tmp_path, scripted, sleeps=[])

    with pytest.raises(ModelAuthenticationError):
        run(client.run_structured(PROMPT, "x", Brief, purpose="x"))
    assert scripted.calls == 1


def test_backoff_grows_and_respects_retry_after() -> None:
    assert backoff_delay(1, 2.0, retry_after=7.5) == 7.5
    for attempt in range(1, 6):
        assert 0 <= backoff_delay(attempt, 2.0) <= 2.0 * 2 ** (attempt - 1)


def test_pacer_spaces_requests() -> None:
    async def scenario() -> float:
        pacer = RequestPacer(rpm=600)  # one request every 0.1 s
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        for _ in range(3):
            await pacer.wait()
        return loop.time() - t0

    assert run(scenario()) >= 0.19


def test_offline_mode_forces_ollama(tmp_path: Path) -> None:
    s = fake_settings(tmp_path, offline_mode=True, ollama_model="local-model")
    assert resolve_provider(s, "gemini") == "ollama"
    assert model_id_for(s, "ollama", "dev") == "local-model"


def test_missing_model_id_is_a_config_error(tmp_path: Path) -> None:
    s = fake_settings(tmp_path, llm_model_eval="")
    with pytest.raises(LLMConfigError, match="LLM_MODEL_EVAL"):
        model_id_for(s, "gemini", "eval")


def test_short_quota_window_is_waited_out_daily_cap_is_not(tmp_path: Path) -> None:
    from pydantic_ai import ModelQuotaExceededError

    sleeps: list[float] = []
    per_minute = ModelQuotaExceededError("test-model", "429 per minute", retry_after=20.0)
    client = make_client(tmp_path, ScriptedModel(per_minute, REFERENCE_BRIEF), sleeps=sleeps)
    run(client.run_structured(PROMPT, "x", Brief, purpose="x"))
    assert sleeps == [21.0]

    daily = ModelQuotaExceededError("test-model", "429 per day", retry_after=40_000.0)
    scripted = ScriptedModel(daily)
    client = make_client(tmp_path, scripted, sleeps=[])
    with pytest.raises(ModelQuotaExceededError):
        run(client.run_structured(PROMPT, "y", Brief, purpose="x"))
    assert scripted.calls == 1


def test_offline_mode_refuses_ollama_cloud_models(tmp_path: Path) -> None:
    from letterlens.llm.client import LLMConfigError, model_id_for

    s = fake_settings(tmp_path, offline_mode=True, ollama_model="glm-5.2:cloud")
    with pytest.raises(LLMConfigError, match="cloud model"):
        model_id_for(s, "ollama", "dev")
    ok = fake_settings(tmp_path, offline_mode=True, ollama_model="qwen2.5:14b")
    assert model_id_for(ok, "ollama", "dev") == "qwen2.5:14b"
