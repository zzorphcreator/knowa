-- Which embedder produced the vectors in chunks.embedding. Exactly one row is
-- active; switching embedders (only allowed via a full rebuild) deactivates the
-- old row instead of deleting it, so the table doubles as an audit history.
--
-- Pre-existing indexes have no row here. Knowa then reads the dimension from the
-- column type vector(N) and adopts the runtime embedder on the next compatible
-- index run.
CREATE TABLE IF NOT EXISTS index_metadata (
    id             SERIAL PRIMARY KEY,
    embedder_class TEXT        NOT NULL,
    model_name     TEXT        NOT NULL,
    dimensions     INT         NOT NULL CHECK (dimensions > 0),
    is_active      BOOLEAN     NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deactivated_at TIMESTAMPTZ
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_index_metadata_one_active
    ON index_metadata (is_active) WHERE is_active;
