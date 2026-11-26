from __future__ import annotations

import pytest
from pydantic import ValidationError

from letterlens.config import Settings


def _settings() -> Settings:
    # _env_file=None: ignore a developer's local .env so the test is hermetic.
    return Settings(_env_file=None)  # type: ignore[call-arg]


def test_defaults_are_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    s = _settings()
    assert s.llm_provider == "gemini"
    assert s.offline_mode is False
    assert s.rerank_enabled is True
    assert s.google_api_key is None
    # No model IDs are invented in code; they must come from config.
    assert s.llm_model_dev == ""


def test_reads_flags_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OFFLINE_MODE", "true")
    monkeypatch.setenv("RERANK_ENABLED", "false")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("DAILY_TOKEN_BUDGET", "1000")
    s = _settings()
    assert s.offline_mode is True
    assert s.rerank_enabled is False
    assert s.llm_provider == "ollama"
    assert s.daily_token_budget == 1000


def test_empty_env_value_means_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    assert _settings().google_api_key is None


def test_secret_is_not_leaked_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "super-secret")
    s = _settings()
    assert "super-secret" not in repr(s)
    assert s.google_api_key is not None
    assert s.google_api_key.get_secret_value() == "super-secret"


@pytest.mark.parametrize(
    ("key", "value"),
    [("LLM_PROVIDER", "openai"), ("DAILY_TOKEN_BUDGET", "0"), ("TORCH_DEVICE", "tpu")],
)
def test_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch, key: str, value: str) -> None:
    monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError):
        _settings()
