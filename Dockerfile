# syntax=docker/dockerfile:1
# One image for the API, the UI and one-off jobs (migrations, ingestion).
# Linux wheels: torch comes from the CPU-only index (see [tool.uv.sources]), so the
# image has no CUDA (~1 GB instead of ~5 GB). Models are downloaded at first use
# into the `hf-cache` volume, not baked into the image.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.18 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/home/app/.cache/huggingface
WORKDIR /app

# Install the large German spaCy model too: --build-arg WITH_NLP_LG=true (+~550 MB).
ARG WITH_NLP_LG=false

# Dependencies first (cached layer), then the project itself.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project \
        $( [ "$WITH_NLP_LG" = "true" ] && echo "--group nlp-lg" )

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev $( [ "$WITH_NLP_LG" = "true" ] && echo "--group nlp-lg" )

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/outbox /app/.cache /home/app/.cache/huggingface \
    && chown -R app:app /app/outbox /app/.cache /home/app/.cache
USER app

EXPOSE 8000 8501
ENTRYPOINT ["sh", "docker/entrypoint.sh"]
CMD ["api"]
