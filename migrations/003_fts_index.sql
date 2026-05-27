-- Stored tsvector column for efficient full-text search.
-- GENERATED ALWAYS AS ... STORED rewrites the pages table on first run.
-- Fast on dev DBs; budget a few seconds on a large production corpus.
DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_name = 'pages' AND column_name = 'fts_vector'
  ) THEN
    ALTER TABLE pages
    ADD COLUMN fts_vector tsvector
    GENERATED ALWAYS AS (
      to_tsvector('english', coalesce(title, '') || ' ' || coalesce(content, ''))
    ) STORED;
  END IF;
END $$;
CREATE INDEX IF NOT EXISTS pages_fts_idx ON pages USING GIN(fts_vector);
