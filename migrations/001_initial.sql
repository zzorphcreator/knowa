-- Enable pgvector
CREATE EXTENSION IF NOT EXISTS vector;

-- Tracks last sync time per source
CREATE TABLE IF NOT EXISTS sync_state (
    source_id      TEXT PRIMARY KEY,
    source_type    TEXT NOT NULL,
    last_synced_at TIMESTAMPTZ,
    label          TEXT
);

-- Full pages (PageIndex)
CREATE TABLE IF NOT EXISTS pages (
    id          TEXT PRIMARY KEY,
    source_id   TEXT NOT NULL,
    source_type TEXT NOT NULL,
    title       TEXT NOT NULL,
    url         TEXT,
    content     TEXT NOT NULL,
    metadata    JSONB DEFAULT '{}',
    last_edited_at TIMESTAMPTZ,
    indexed_at  TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_pages_source ON pages(source_id, source_type);
CREATE INDEX IF NOT EXISTS idx_pages_title ON pages USING gin(to_tsvector('english', title));

-- Hierarchical chunks (HierarchicalRAG)
CREATE TABLE IF NOT EXISTS chunks (
    id          TEXT PRIMARY KEY,
    page_id     TEXT NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    parent_id   TEXT,                          -- NULL for parent chunks
    chunk_type  TEXT NOT NULL CHECK (chunk_type IN ('parent', 'child')),
    content     TEXT NOT NULL,
    token_count INT,
    embedding   vector(1536),                  -- text-embedding-3-small dimension
    chunk_index INT,
    metadata    JSONB DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_chunks_page ON chunks(page_id);
CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks(parent_id);
-- The vector index is created in 004_vector_index.sql, not here. Creating it in this
-- file meant run_migrations() built it on an empty table at first startup, which left
-- ivfflat's centroids computed over no rows. See CLAUDE.md "Known issues".

-- Graph nodes
CREATE TABLE IF NOT EXISTS graph_nodes (
    id          TEXT PRIMARY KEY,
    page_id     TEXT NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    label       TEXT NOT NULL,
    entity_type TEXT,
    metadata    JSONB DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_graph_nodes_label ON graph_nodes(label);
CREATE INDEX IF NOT EXISTS idx_graph_nodes_page ON graph_nodes(page_id);

-- Graph edges
CREATE TABLE IF NOT EXISTS graph_edges (
    id          TEXT PRIMARY KEY,
    source_id   TEXT NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
    target_id   TEXT NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
    relation    TEXT NOT NULL,
    page_id     TEXT NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    metadata    JSONB DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_graph_edges_source ON graph_edges(source_id);
CREATE INDEX IF NOT EXISTS idx_graph_edges_target ON graph_edges(target_id);
