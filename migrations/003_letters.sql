-- Letters a user uploaded and we extracted. `/ask` can refer to one by id;
-- only its owner may use it. (Phase 4 builds conversation memory on top.)
CREATE TABLE IF NOT EXISTS letters (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner       text NOT NULL,
    filename    text NOT NULL,
    text        text NOT NULL,
    brief       jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS letters_owner_created ON letters (owner, created_at DESC);
