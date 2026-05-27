# Knowa — Design Document

## 1. Purpose

Knowa ingests organizational wikis (Notion and Confluence Cloud, others via plugin interface) into a
queryable knowledge base backed by PostgreSQL. It exposes a REST API that supports chat UI
queries, agent tool calls, and programmatic access — all from a single hybrid retrieval layer.

Design constraints:
- Minimize LLM API costs during indexing (zero LLM calls at build time)
- Support incremental weekly rebuilds (only re-process changed pages)
- Keep infrastructure to a single PostgreSQL instance (no separate vector or graph DBs)
- Make source connectors pluggable without touching retrieval or API code

---

## 2. Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                        WikiSource Interface                           │
│  NotionConnector    ConfluenceConnector    LocalDirectoryConnector    │
│  fetch_all_pages()  get_changed_since(ts)  .md .txt .pdf .docx       │
└──────────────────────────────┬───────────────────────────────────────┘
                                │ WikiPage objects
┌──────────────────────────────▼───────────────────────────────────────┐
│                        Ingestion Pipeline                             │
│  1. Upsert page to PageIndex                                          │
│  2. Chunk → Hierarchical RAG (tiktoken, no LLM)                       │
│  3. Embed child chunks only (OpenAI text-embedding-3-small)           │
│  4. Extract entities/relations (spaCy, no LLM)                        │
│  5. Update sync_state timestamp                                        │
└──────────────────────────────┬───────────────────────────────────────┘
                                │
┌──────────────────────────────▼───────────────────────────────────────┐
│                       PostgreSQL + pgvector                           │
│  pages       — PageIndex (title + content, fts_vector GIN index)      │
│  chunks      — Hierarchical RAG (parent+child, embedding vector(N))   │
│  graph_nodes — Entity nodes (spaCy NER)                               │
│  graph_edges — Co-occurrence relations between entities               │
│  sync_state  — Last sync timestamp + friendly label per source        │
└──────────────────────────────┬───────────────────────────────────────┘
                                │
┌──────────────────────────────▼───────────────────────────────────────┐
│                        Hybrid Retriever                               │
│  ┌─────────────────────┐  ┌──────────────────┐  ┌──────────────────┐ │
│  │  Vector search      │  │  FTS on pages    │  │  Graph search    │ │
│  │  (pgvector cosine)  │  │  (tsvector GIN)  │  │  (entity labels) │ │
│  └──────────┬──────────┘  └────────┬─────────┘  └────────┬─────────┘ │
│             └─────────────────[parallel]──────────────────┘           │
│  Expand matched children → parent chunks                               │
│  Merge all results → OpenAI synthesis                                  │
└───────────────────────┬──────────────────────────┬────────────────────┘
                         │                          │
┌────────────────────────▼──────┐  ┌───────────────▼────────────────────┐
│   Command-Line Interface      │  │         FastAPI REST Layer          │
│   (no server required;        │  │                                      │
│    direct DB connection)      │  │  POST /query    — hybrid query       │
│                                │  │  POST /admin/rebuild — rebuild       │
│   knowa chat   — query         │  │  GET  /health   — liveness check    │
│   knowa bench  — benchmark     │  │  /admin/ui      — browser dashboard │
│   knowa index  — ingest        │  │  Auth: X-API-Key header             │
│   knowa list   — show sources  │  └──────────┬──────────┬──────────────┘
│   knowa clear  — delete source │             │          │
│   knowa debug  — graph info    │        Chat UI /   Agent / SDK
└────────────────────────────────┘        Admin UI
```

---

## 3. Component Breakdown

### 3.1 Source Connector Interface (`src/connectors/base.py`)

The `WikiSource` abstract base class every connector must implement:

| Method | Purpose |
|---|---|
| `fetch_all_pages()` | Full workspace scan (used on first run) |
| `fetch_page(id)` | Single page retrieval |
| `get_changed_since(ts)` | Incremental sync — pages edited after timestamp |
| `get_deleted_since(ts)` | Pages deleted since timestamp |

`source_type` (e.g. `"notion"`) and `source_id` (workspace identifier) are required properties.
Multiple connectors can be registered simultaneously — all feed into the same indexes.

Adding a new source connector requires only: implement the interface, register in `admin.py`.

### 3.2 Notion Connector (`src/connectors/notion.py`)

- Uses Notion's official `notion-client` SDK
- Block types handled: paragraph, headings, lists, toggles, code, quotes, callouts, tables, databases, images
- Blocks converted to Markdown before storage (all downstream processing is text-agnostic)
- Pagination handled automatically for both page search and block retrieval
- `fetch_page_recursive` traverses child pages depth-first — container pages with no body text are indexed with 0 chunks; their sub-pages each get their own chunks
- `get_deleted_since` returns empty — Notion API does not expose deleted pages directly

### 3.3 Confluence Connector (`src/connectors/confluence.py`)

- Targets Confluence Cloud (`*.atlassian.net`) using the REST API v1 (`/wiki/rest/api`)
- Auth: HTTP Basic with Atlassian email + API token
- Fetches all pages in a configured space key; pagination via `start`/`limit` (50 per request)
- Incremental sync uses CQL: `type=page AND space="{key}" AND lastModified>"{ts}"`
- Page bodies arrive as Confluence storage format (XHTML with `<ac:*>` macro namespaces):
  - Code macros (`<ac:structured-macro ac:name="code">`) are pre-processed into standard `<pre><code>` blocks via regex before conversion
  - `markdownify` then converts the resulting HTML to markdown — handles headings, lists, tables, inline formatting
  - Unknown `ac:*` / `ri:*` tags are stripped; text content is preserved
- `source_id` is `{domain}/{SPACE_KEY}` — enables multiple spaces to be indexed independently with separate sync state
- `get_deleted_since` returns empty — no deleted-page API in Confluence Cloud

### 3.4 Ingestion Pipeline (`src/indexing/pipeline.py`)

Two modes:

**Incremental sync** (`run_incremental_sync`):
- Checks `sync_state` table for last run timestamp
- Calls `get_changed_since(last_synced_at)` — only fetches changed pages
- On first run (no timestamp): falls back to full scan
- Saves new timestamp on completion

**Full rebuild** (`run_full_rebuild`):
- Deletes the `sync_state` record for the source, then calls incremental sync
- Results in a full re-index of all pages
- Available via `POST /admin/rebuild?full=true`

### 3.5 Hierarchical Chunker (`src/indexing/chunker.py`)

```
Full page content
    │
    ├── Parent chunk 0  (up to 2048 tokens)
    │       ├── Child chunk 0-0  (up to 512 tokens)
    │       ├── Child chunk 0-1
    │       └── Child chunk 0-2
    │
    └── Parent chunk 1
            ├── Child chunk 1-0
            └── ...
```

- Token counting via `tiktoken` (cl100k_base encoding)
- Overlap: 50 tokens between adjacent windows (configurable)
- Only **child chunks** receive embeddings — parents stored as plain text, fetched by ID
- This halves embedding cost while keeping full context available for synthesis

### 3.6 Graph Extractor (`src/indexing/graph_extractor.py`)

- Uses spaCy `en_core_web_sm` — runs locally, zero API cost
- Extracts named entities (PERSON, ORG, GPE, PRODUCT, etc.) as graph nodes
- Edges: sentence-level co-occurrence between entity pairs (`related_to` relation)
- Deduplicates entities within a page by (label, entity_type)
- Pages with > 100,000 characters are truncated before spaCy processing

**Why not LLM-based extraction?**
LlamaIndex's PropertyGraphIndex calls the LLM once per chunk to extract triplets. At 5,000 pages
with 3 chunks/page, this is 15,000 LLM calls per weekly rebuild — ~$49/rebuild at GPT-4o pricing
or ~$3/rebuild at GPT-4o-mini. spaCy eliminates this entirely with no quality loss for co-occurrence
graphs. Semantic relationship extraction (if needed later) can be added as an opt-in enrichment step.

### 3.7 Embedder (`src/indexing/embedder.py`)

- Model: `text-embedding-3-small` — 80% cheaper than `ada-002`, equal or better quality
- Dimension: configurable via `EMBEDDING_DIMENSIONS` env var (default 1536; `text-embedding-3-small` max 1536, `text-embedding-3-large` max 3072)
- Batched: 100 texts per API call to minimize request overhead

### 3.8 Hybrid Retriever (`src/retrieval/hybrid.py`)

The three retrieval paths run in parallel via `ThreadPoolExecutor(max_workers=3)`:

| Thread | Work |
|---|---|
| Vector | `embed_query` (OpenAI API) → `search_chunks` → `get_parent_chunks_batch` |
| FTS | `search_pages` on `fts_vector` GIN index |
| Graph | `search_many` on entity node labels |

After all threads complete, a single `get_pages_by_ids` batch fetch supplies page metadata for both the vector and FTS paths. Token stats are cached with a 5-minute TTL to avoid a table scan on every query.

`response_mode` flag controls output:

| Mode | Returns |
|---|---|
| `answer_only` | Answer text only |
| `with_citations` | Answer + source page titles/URLs |
| `with_chunks` | Answer + raw retrieved chunks with scores |
| `full` | All of the above |

### 3.9 Command-Line Interface (`cli.py`)

The CLI is a pip-installed console script (`pyproject.toml` entry point). It connects directly to the database — no server required. `sys.path` is patched at startup so `config.py` and `src/` are importable from any working directory.

| Command | What it does |
|---|---|
| `knowa index <dir>` | Index a local directory; runs the full Ingestion Pipeline |
| `knowa chat` | Interactive REPL or single-shot query via the Hybrid Retriever |
| `knowa bench <file>` | Run benchmark questions with and without the index; compare answers and timing |
| `knowa list` | Show all indexed sources with page/chunk counts and labels |
| `knowa clear` | Delete a source from all indexes by path, label, or source ID |
| `knowa debug` | Show graph backend stats (node/edge counts, sample entities) |

The `LocalDirectoryConnector` is only accessible through the CLI — it is not registered in the API's `_get_sources()`. Notion and Confluence sources are accessible via both paths (API rebuild triggers them; CLI `knowa index` is for local directories).

---

## 4. Database Schema

```sql
-- Tracks last sync time and friendly label per source connector
sync_state (source_id PK, source_type, label, last_synced_at)

-- Full pages — the PageIndex
pages (id PK, source_id, source_type, title, url, content,
       metadata JSONB, last_edited_at, indexed_at,
       fts_vector tsvector GENERATED ALWAYS AS (
         to_tsvector('english', coalesce(title,'') || ' ' || coalesce(content,''))
       ) STORED)
  INDEX: GIN on fts_vector   (added by migration 003)
  INDEX: btree on source_id

-- Hierarchical chunks with vectors
chunks (id PK, page_id FK, parent_id nullable,
        chunk_type CHECK('parent'|'child'),
        content, token_count, embedding vector(N),  -- N = EMBEDDING_DIMENSIONS (default 1536)
        chunk_index, metadata JSONB)
  INDEX: IVFFlat on embedding (cosine, 100 lists)
  INDEX: btree on page_id, parent_id

-- Graph nodes (entities)
graph_nodes (id PK, page_id FK, source_id, label, entity_type, metadata JSONB)
  INDEX: btree on source_id, page_id

-- Graph edges (co-occurrence relations)
graph_edges (id PK, source_node_id FK, target_node_id FK, relation,
             page_id FK, metadata JSONB)
```

Cascading deletes: removing a page automatically removes its chunks, graph nodes, and graph edges.

---

## 5. API Reference

### `POST /query`

**Headers:** `X-API-Key: <key>`

**Request:**
```json
{
  "question": "What are our gross margins on the Pro plan?",
  "response_mode": "with_citations"
}
```

**Response (`with_citations`):**
```json
{
  "answer": "The Pro plan yields approximately 44.4% gross margin...",
  "citations": [
    {
      "page_id": "abc123",
      "title": "Profit Margins",
      "url": "https://notion.so/...",
      "source_type": "notion"
    }
  ],
  "chunks": null
}
```

`response_mode` options: `answer_only` | `with_citations` | `with_chunks` | `full`

---

### `POST /admin/rebuild`

**Headers:** `X-API-Key: <key>`

**Query params:**
- `?full=true` — force complete re-index (default: incremental)
- `?source_type=notion|confluence|local` — limit to one source type
- `?source_id=<path>` — required when `source_type=local`

**Response:**
```json
{ "status": "accepted", "message": "Background incremental sync started for notion." }
```

Rebuild runs in the background — the endpoint returns immediately.

---

### `GET /admin/sources`

**Headers:** `X-API-Key: <key>`

Returns all indexed sources from `sync_state` with live page/chunk counts and which cloud
connectors are configured.

**Response:**
```json
{
  "sources": [
    {
      "source_id": "abc123",
      "source_type": "notion",
      "label": "Engineering Docs",
      "last_synced_at": "2024-01-15T02:00:00",
      "page_count": 89,
      "chunk_count": 312
    }
  ],
  "configured": { "notion": true, "confluence": false }
}
```

---

### `GET /admin/graph`

**Headers:** `X-API-Key: <key>`

**Query params:**
- `?source_id=<id>` — scope to one source (optional)
- `?search=<term>` — filter entities by label substring (optional)
- `?limit=<n>` — top-N entities by connection count, 10–500 (default 200)

Returns aggregated graph data for visualization. `graph_nodes` stores one row per entity per
page; this endpoint collapses them to logical nodes by `(lower(label), entity_type)` and maps
edges accordingly. Logical node ID = MD5(`lower(label)|entity_type`)[:16].

**Response:**
```json
{
  "nodes": [
    { "id": "a3f9...", "label": "OpenAI", "entity_type": "ORG", "page_count": 8, "edge_count": 42 }
  ],
  "edges": [
    { "from": "a3f9...", "to": "b7c2...", "weight": 12 }
  ],
  "total_physical_nodes": 3240,
  "total_graph_edges": 8901,
  "total_pages": 20
}
```

---

### `GET /health`

No auth required.

**Response:** `{ "status": "ok" }`

---

## 6. Cost Model

### Indexing (weekly rebuild, 5,000-page workspace)

| Approach | Weekly cost | Annual cost |
|---|---|---|
| POC (LlamaIndex + LLM extraction + ada-002, full rebuild) | ~$49 | ~$2,560 |
| Production (spaCy + 3-small + incremental, 10% change rate) | ~$0.01 | ~$0.52 |
| **Saving** | **~99.9%** | **~$2,559** |

Three sources of saving:
1. **spaCy replaces LLM extraction** → 100% of extraction cost eliminated
2. **text-embedding-3-small replaces ada-002** → 80% cheaper per token
3. **Incremental sync at 10% change rate** → 90% volume reduction

### Query-time costs
Query costs are identical between POC and production — both call OpenAI per query.
Estimated cost per query: ~$0.002–$0.01 depending on context size and model.

---

## 7. Extension Points

### Adding a new source connector
1. Implement the `WikiSource` ABC in `src/connectors/<name>.py`
2. Register the connector in `src/api/routes/admin.py` → `_get_sources()`
3. No changes to indexing, storage, retrieval, or API code

### Upgrading to semantic graph extraction
Replace `extract_graph()` in `graph_extractor.py` with an LLM-based extractor.
The storage and retrieval layer is already wired — only the extractor function changes.
Consider making this opt-in per source to control cost.

### Multi-LLM routing at query time
Add a `complexity` field to `QueryRequest` and branch in `hybrid.py` on `settings.openai_model`
vs a separate `settings.openai_model_simple`. The retrieval layer is model-agnostic.

### Scaling the vector index
The IVFFlat index with 100 lists works well to ~1M vectors. Beyond that:
- Increase `lists` proportionally (rule of thumb: `sqrt(num_vectors)`)
- Or migrate to HNSW: `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)`
  (HNSW has better recall but higher build time and memory)
