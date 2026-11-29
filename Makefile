.DEFAULT_GOAL := help
.PHONY: help setup up down docker-up docker-ingest docker-logs migrate test test-llm lint fmt typecheck run ui letters eval-extraction fetch ingest check-reference eval-grid eval-answers eval-gate eval-gate-record mcp mcp-stdio redteam eval-extraction-guarded clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

setup: ## Install dependencies and create .env from .env.example
	uv sync --group nlp-lg   # incl. the large German spaCy model for PII detection
	@test -f .env || (cp .env.example .env && echo "created .env from .env.example")

up: ## Start Postgres (+pgvector) only, for local development
	docker compose up -d --wait postgres

down: ## Stop containers (data volume is kept)
	docker compose down

docker-up: ## Full stack in Docker: build, start postgres + api + ui, wait until healthy
	docker compose up -d --build --wait

docker-ingest: ## Build the knowledge base inside Docker (downloads bge-m3 on first run)
	docker compose run --rm ingest

docker-logs: ## Follow api + ui logs
	docker compose logs -f api ui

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

fetch: ## Download confirmed public sources (data/sources.yaml) into data/raw/
	uv run python scripts/fetch_corpus.py

INDEX ?= section_1600
ingest: ## Chunk + embed the public corpus into INDEX (incremental), e.g. make ingest INDEX=recursive_800_100
	uv run python -m letterlens.ingestion --index $(INDEX)

check-reference: ## Phase 2 acceptance: reference question x 3 languages x 4 runs (real LLM calls)
	uv run python scripts/check_reference.py

eval-grid: ## Retrieval grid (chunker x size x reranker x embedder) -> eval/results/retrieval_grid.md
	uv run python scripts/run_eval.py retrieval --grid

eval-answers: ## Answer quality with LLM judge on the default config -> eval/results/answers.md
	uv run python scripts/run_eval.py answers

eval-gate: ## CI eval gate: replay the recorded 10-question subset, check eval/thresholds.yaml
	uv run python scripts/run_eval.py gate --mode replay

eval-gate-record: ## Re-record the gate cache with real models (then commit eval/cache/gate/)
	uv run python scripts/run_eval.py gate --mode record

mcp: ## MCP knowledge server over streamable HTTP on :8001/mcp (identity: X-User-Id header)
	uv run python -m letterlens.mcp_server --transport http

mcp-stdio: ## MCP knowledge server over stdio (identity: MCP_STDIO_USER), e.g. for MCP Inspector
	uv run python -m letterlens.mcp_server --transport stdio

LABEL ?= after
redteam: ## red-team attacks through the API with the real LLM (LABEL=before|after)
	uv run python scripts/run_redteam.py --label $(LABEL)

eval-extraction-guarded: ## extraction accuracy with the Phase 5 input guardrails (gemini)
	uv run python scripts/run_eval.py extraction --providers gemini --guarded

clean: ## Remove caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
