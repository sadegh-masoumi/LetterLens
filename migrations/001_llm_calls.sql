-- One row per LLM call (including cache hits, which cost 0 tokens).
-- Used for the daily token budget and for cost reporting.
CREATE TABLE IF NOT EXISTS llm_calls (
    id              bigserial PRIMARY KEY,
    created_at      timestamptz NOT NULL DEFAULT now(),
    provider        text NOT NULL,
    model           text NOT NULL,
    purpose         text NOT NULL,          -- e.g. "extract_letter"
    prompt_tag      text NOT NULL,          -- e.g. "extract_letter.v1"
    input_tokens    integer NOT NULL,
    output_tokens   integer NOT NULL,
    cost_usd        numeric(12, 6),         -- NULL when the model has no price entry
    latency_ms      integer NOT NULL,
    cached          boolean NOT NULL,
    attempts        smallint NOT NULL,      -- 1 = no retry was needed
    status          text NOT NULL           -- "ok" | "error"
);

-- The budget query sums tokens since midnight (UTC).
CREATE INDEX IF NOT EXISTS llm_calls_created_at_idx ON llm_calls (created_at);
