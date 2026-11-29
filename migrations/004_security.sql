-- Phase 5: audit log and server-side PII mappings.

-- Who did what, with which model and prompt, what the guardrails decided,
-- which tools ran and what a human approved. Append-only by convention; in a
-- regulated setting (banking, GxP) this table is what an auditor asks for.
CREATE TABLE IF NOT EXISTS audit_log (
    id                  bigserial PRIMARY KEY,
    created_at          timestamptz NOT NULL DEFAULT now(),
    request_id          text,                 -- = Langfuse trace id = X-Request-Id
    user_id             text,
    event               text NOT NULL,        -- letter_extract | ask | chat | approval | action_executed
    model_ids           text[] NOT NULL DEFAULT '{}',
    prompt_versions     text[] NOT NULL DEFAULT '{}',
    input_sha256        text,                 -- hash, not the input: no personal data here
    guardrails          jsonb NOT NULL DEFAULT '{}',
    tools_called        jsonb NOT NULL DEFAULT '[]',
    approval            jsonb,
    outcome             text NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_log_user_time ON audit_log (user_id, created_at);
CREATE INDEX IF NOT EXISTS audit_log_event_time ON audit_log (event, created_at);

-- Per-user PII vault: token -> original value. Server-side only; the LLM, the
-- letters table, the chunks and the agent checkpoints only ever hold tokens.
-- One vault per user (not per letter): the same value gets the same token in
-- every letter, document and message of that user, so tokens never collide
-- when several of a user's documents meet in one conversation.
CREATE TABLE IF NOT EXISTS pii_vault (
    owner       text NOT NULL,
    token       text NOT NULL,                -- e.g. <IBAN_1>
    entity      text NOT NULL,                -- e.g. IBAN
    value       text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (owner, token),
    UNIQUE (owner, entity, value)
);

ALTER TABLE letters ADD COLUMN IF NOT EXISTS security_notices jsonb NOT NULL DEFAULT '[]';
