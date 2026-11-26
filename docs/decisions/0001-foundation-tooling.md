# ADR 0001: Foundation tooling and conventions

- **Status:** accepted
- **Date:** 2026-11-26

## Context

Phase 0 sets up the repository. The spec fixes most technology choices (section 3); a few details were left open and are recorded here.

## Decisions

1. **Name.** The project and package are called `letterlens` (not `amtsbrief-assistant` as in the spec draft). The repository is public from day one.
2. **Dependency pinning.** Dependencies are added with `uv add --bounds exact`, so `pyproject.toml` contains `==` pins and `uv.lock` pins the full tree. LLM libraries change fast; exact pins make results reproducible.
3. **Migrations.** A ~60-line runner (`letterlens.db.migrate`) applies `migrations/NNN_name.sql` in order. Each file runs in its own transaction and is stored in `schema_migrations` with a SHA-256 checksum, so editing an applied migration fails loudly. A Postgres advisory lock serialises concurrent runs. We did not use Alembic or yoyo: the spec wants SQL visible for learning, and we need no down-migrations.
4. **Liveness vs readiness.** `/health` never touches dependencies; `/health/ready` checks Postgres and returns 503 when it is down. This maps directly to container/Kubernetes probes later.
5. **Settings.** One `pydantic-settings` class. Empty env values (`GOOGLE_API_KEY=`) count as unset (`env_ignore_empty`). Secrets are `SecretStr`. Model IDs default to empty strings: they are chosen from the provider's current model list in Phase 1, never invented in code.
6. **Test layers.** `tests/unit` runs without network or DB. Tests that need Postgres use the `database_url` fixture: they **skip** locally when Postgres is down and **fail** in CI (`CI` env var), so CI can never go green by skipping. Tests that call real LLMs are marked `llm` and are opt-in.
7. **CI.** A single GitHub Actions job runs ruff (lint + format check), mypy, migrations and pytest against a `pgvector/pgvector:0.8.7-pg17` service container, the same image as local `docker compose`.

## Consequences

- No ORM: repositories in later phases write SQL by hand with psycopg 3.
- The Postgres image tag is pinned; upgrading pgvector is a deliberate change in two places (`docker-compose.yml`, `ci.yml`).
