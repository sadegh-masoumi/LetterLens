.DEFAULT_GOAL := help
.PHONY: help setup up down migrate test test-llm lint fmt typecheck run ui letters eval-extraction clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

setup: ## Install dependencies and create .env from .env.example
	uv sync
	@test -f .env || (cp .env.example .env && echo "created .env from .env.example")

up: ## Start Postgres (+pgvector) and wait until healthy
	docker compose up -d --wait

down: ## Stop containers (data volume is kept)
	docker compose down

migrate: ## Apply SQL migrations from migrations/
	uv run python -m letterlens.db.migrate

test: ## Run tests without real LLM calls
	uv run pytest -m "not llm"

test-llm: ## Run only tests that call a real LLM (costs tokens)
	uv run pytest -m llm

lint: ## Ruff lint + format check + mypy
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

fmt: ## Auto-format and fix lint issues
	uv run ruff format .
	uv run ruff check --fix .

typecheck: ## mypy only
	uv run mypy

run: ## Start the API with auto-reload on :8000
	uv run uvicorn letterlens.api.main:app --reload --port 8000

ui: ## Start the Streamlit UI on :8501
	uv run streamlit run src/letterlens/ui/app.py

letters: ## Regenerate the synthetic letters (deterministic)
	uv run python scripts/generate_letters.py

eval-extraction: ## Field accuracy of letter extraction, gemini vs ollama (cached)
	uv run python scripts/run_eval.py extraction

clean: ## Remove caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
