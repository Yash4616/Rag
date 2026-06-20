-- Idempotent schema. Applied on first container init and re-runnable via `make db-migrate`.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    doc_id       TEXT     NOT NULL,
    source_path  TEXT     NOT NULL,
    chunk_index  INTEGER  NOT NULL,
    text         TEXT     NOT NULL,
    embedding    vector(1024),
    token_count  INTEGER  NOT NULL DEFAULT 0,
    -- embed_model lets the Phase-3 A/B (bge-m3 vs mxbai-embed-large) coexist in one table.
    embed_model  TEXT     NOT NULL DEFAULT 'bge-m3',
    ts           tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (embed_model, doc_id, chunk_index)
);

-- HNSW over cosine. vector(1024) is under pgvector's 2000-dim HNSW limit (no halfvec needed).
-- pgvector 0.8 supports iterative index scans, so the embed_model WHERE filter keeps recall.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS chunks_ts_gin     ON chunks USING gin (ts);
CREATE INDEX IF NOT EXISTS chunks_doc_id     ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS chunks_embed_model ON chunks (embed_model);
