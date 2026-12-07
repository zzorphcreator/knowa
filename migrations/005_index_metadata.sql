-- Tracks which embedder configuration the index was built with.
-- Exactly one row is active at a time; superseded rows are kept (is_active = FALSE)
-- as an audit history of embedding configuration changes.
--
-- run_migrations() re-runs every .sql on each startup, so everything here is
-- guarded to be a no-op once applied.

CREATE TABLE IF NOT EXISTS index_metadata (
    id              SERIAL PRIMARY KEY,
    embedder_class  TEXT NOT NULL,
    model_name      TEXT NOT NULL,
    dimensions      INT NOT NULL CHECK (dimensions > 0),
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- Partial unique index: all active rows have is_active = TRUE, so at most one
-- row can be active. Inactive rows are retained for audit history.
CREATE UNIQUE INDEX IF NOT EXISTS uq_index_metadata_single_active
    ON index_metadata (is_active) WHERE is_active;

CREATE INDEX IF NOT EXISTS idx_index_metadata_created ON index_metadata(created_at);
