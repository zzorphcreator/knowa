-- Rebuilds the chunk vector index. Fixes two compounding defects that made
-- vector search silently return fewer rows than LIMIT asked for — sometimes
-- none — with no error and nothing logged.
--
--   1. Parent chunks were stored with a 1536-dim zero vector (pipeline.py) and
--      indexed alongside children, so the index carried twice the rows it needed
--      and half of them were identical zeros whose cosine distance is undefined.
--      search_chunks only ever queries chunk_type = 'child'.
--   2. The index lived in 001_initial.sql, which run_migrations() executes at
--      every startup — including the first, when the table is empty. ivfflat
--      computes its k-means centroids at build time, so they were derived from
--      no rows and recall stayed degraded permanently.
--
-- Measured on a 224-page corpus before the fix: top_k_chunks=5 returned
-- 1, 5, 0, 1, 5, 1, 5, 4, 2, 5, 2, 4 children. After: 5 every time.
--
-- run_migrations() re-runs every .sql on each startup, so everything here is
-- guarded to be a no-op once applied.

-- Parents are fetched by id, never by similarity — they need no vector at all.
UPDATE chunks SET embedding = NULL
WHERE chunk_type = 'parent' AND embedding IS NOT NULL;

DROP INDEX IF EXISTS idx_chunks_embedding;

DO $$
DECLARE
    n_children bigint;
    n_lists    int;
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_indexes WHERE indexname = 'idx_chunks_embedding_child'
    ) THEN
        RETURN;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_am WHERE amname = 'hnsw') THEN
        -- Preferred. HNSW builds incrementally, so creating it on an empty table
        -- is harmless, and it has no probes/lists truncation mode.
        CREATE INDEX idx_chunks_embedding_child ON chunks
            USING hnsw (embedding vector_cosine_ops)
            WHERE chunk_type = 'child';
    ELSE
        -- Fallback for pgvector < 0.5. Size lists to the data rather than
        -- hardcoding 100: with 224 rows that gave ~2 vectors per list, and a
        -- single probe then returned almost nothing.
        SELECT COUNT(*) INTO n_children FROM chunks WHERE chunk_type = 'child';
        n_lists := GREATEST(1, LEAST((n_children / 1000)::int, 1000));
        EXECUTE format(
            'CREATE INDEX idx_chunks_embedding_child ON chunks '
            'USING ivfflat (embedding vector_cosine_ops) '
            'WITH (lists = %s) WHERE chunk_type = ''child''',
            n_lists
        );
    END IF;
END $$;
