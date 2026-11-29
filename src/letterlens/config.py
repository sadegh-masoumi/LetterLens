"""Application settings.

Every model ID, device, budget and feature flag is read from the environment
(or a local `.env` file). Nothing model-specific is hard-coded elsewhere.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # `GOOGLE_API_KEY=` in .env means "not set", not "empty string".
        env_ignore_empty=True,
    )

    # --- LLM -----------------------------------------------------------------
    google_api_key: SecretStr | None = None
    llm_provider: Literal["gemini", "ollama"] = "gemini"
    # Model IDs are deliberately empty by default: they are chosen from the
    # current provider model list in Phase 1 and only ever live in config.
    llm_model_dev: str = ""
    llm_model_eval: str = ""
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = ""

    # --- LLM client behaviour (Phase 1) --------------------------------------
    llm_max_concurrency: int = Field(default=2, ge=1)
    # Free-tier Gemini limits are per project and only visible in AI Studio;
    # keep this conservative. 0 disables the requests-per-minute limiter.
    gemini_rpm: int = Field(default=10, ge=0)
    llm_max_retries: int = Field(default=4, ge=0)
    llm_backoff_base_s: float = Field(default=2.0, gt=0)
    llm_timeout_s: float = Field(default=120.0, gt=0)
    # Response cache: on for eval runs, off by default for interactive use.
    llm_cache_enabled: bool = False
    llm_cache_dir: Path = Path(".cache/llm")
    llm_prices_file: Path = Path("llm_prices.toml")

    # --- Embeddings and re-ranking -------------------------------------------
    embedder: Literal["local", "gemini"] = "local"
    embed_model_local: str = "BAAI/bge-m3"
    rerank_enabled: bool = True
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    torch_device: Literal["mps", "cuda", "cpu"] = "mps"
    # Gemini embedding model (alternative to the local one). Stable, supports
    # task types (document vs query) and reduced output dimensions.
    embed_model_gemini: str = "gemini-embedding-001"
    # Fixed by the `chunks.embedding vector(1024)` column; every embedder must match.
    embed_dims: int = 1024
    embed_batch_size: int = Field(default=16, ge=1)

    # --- Retrieval (Phase 2) -------------------------------------------------
    default_index: str = "section_1600"
    retrieval_k_vector: int = Field(default=20, ge=1)
    retrieval_k_fts: int = Field(default=20, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    rerank_candidates: int = Field(default=30, ge=1)
    rerank_top_n: int = Field(default=6, ge=1)

    # --- Storage -------------------------------------------------------------
    database_url: str = "postgresql://letterlens:letterlens@localhost:5432/letterlens"

    # --- Observability -------------------------------------------------------
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    otel_exporter_otlp_endpoint: str | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- Cost control and feature flags --------------------------------------
    daily_token_budget: int = Field(default=2_000_000, gt=0)
    offline_mode: bool = False

    # --- Agent / MCP (Phase 4) ----------------------------------------------
    # Empty = the agent talks to an in-process MCP server (same protocol, shared
    # models). Set e.g. http://localhost:8001/mcp to use a separately running server.
    mcp_url: str | None = None
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8001
    # Identity for the stdio transport (MCP Inspector / Claude Desktop): no headers there.
    mcp_stdio_user: str | None = None
    # Public holidays for deadline computation (Bundesland code, e.g. RP, BY, NW).
    holiday_state: str = "RP"
    outbox_dir: Path = Path("outbox")
    reminder_days_before: int = Field(default=5, ge=0)

    # --- Guardrails (Phase 5) ------------------------------------------------
    pii_masking_enabled: bool = True
    pii_spacy_model: str = "de_core_news_lg"  # falls back to de_core_news_sm if not installed
    injection_detection_enabled: bool = True
    max_letter_chars: int = Field(default=30_000, ge=1000)
    # Approved side-effect actions (reminders, drafts) per user and day.
    action_rate_limit_per_day: int = Field(default=10, ge=1)

    # --- Upload limits -------------------------------------------------------
    max_upload_mb: int = Field(default=10, ge=1)
    max_pdf_pages: int = Field(default=20, ge=1)

    # --- UI ------------------------------------------------------------------
    api_base_url: str = "http://localhost:8000"

    @field_validator("mcp_url")
    @classmethod
    def _mcp_url_is_http(cls, v: str | None) -> str | None:
        # An empty value with an inline comment in an env file (`MCP_URL=   # ...`) is read
        # by docker compose as the comment itself: fail with a clear message instead.
        if v and not v.startswith(("http://", "https://")):
            raise ValueError(f"MCP_URL must be empty or an http(s) URL, got {v!r}")
        return v or None


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings (cached; call `get_settings.cache_clear()` in tests)."""
    return Settings()
