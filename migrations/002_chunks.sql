-- Knowledge base: named indexes, their documents and chunks.
--
-- An "index" is one complete chunking + embedding configuration
-- (e.g. section_800 with bge-m3). Several indexes live side by side so the
-- Phase 3 grid can compare them. Embeddings of different models are never
-- mixed in one index: the model and dimension are fixed per index.

CREATE TABLE IF NOT EXISTS indexes (
    name         text PRIMARY KEY,
    chunker      text NOT NULL,              -- e.g. "section_800"
    embed_model  text NOT NULL,              -- e.g. "BAAI/bge-m3"
    dims         integer NOT NULL CHECK (dims = 1024),
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    id            bigserial PRIMARY KEY,
    index_name    text NOT NULL REFERENCES indexes (name) ON DELETE CASCADE,
    source        text NOT NULL,             -- e.g. "ao_schaetzung"
    owner         text NOT NULL,             -- "public" or a user id
    title         text NOT NULL,
    content_hash  text NOT NULL,             -- hash of the whole document: skip if unchanged
    updated_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (index_name, owner, source)
);

CREATE TABLE IF NOT EXISTS chunks (
    id            bigserial PRIMARY KEY,
    index_name    text NOT NULL REFERENCES indexes (name) ON DELETE CASCADE,
    document_id   bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    source        text NOT NULL,
    owner         text NOT NULL,
    lang          text NOT NULL DEFAULT 'de',
    page          integer,                   -- NULL for statutes (no pages)
    section       text,                      -- e.g. "§ 162 AO"
    chunk_no      integer NOT NULL,
    content       text NOT NULL,
    content_hash  text NOT NULL,             -- skip re-embedding unchanged chunks
    embedding     vector(1024) NOT NULL,
    -- Full-text search vector, computed by Postgres with German stemming and
    -- stop words ("Belegen" -> "beleg", "die" dropped).
    tsv           tsvector GENERATED ALWAYS AS (to_tsvector('german', content)) STORED,
    UNIQUE (document_id, content_hash)
);

-- Approximate nearest-neighbour search on cosine distance (operator <=>).
-- HNSW = a layered proximity graph: fast, good recall, no training step.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);

-- Every query filters on index + owner (access control lives in SQL).
CREATE INDEX IF NOT EXISTS chunks_index_owner ON chunks (index_name, owner);
