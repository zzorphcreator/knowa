import json

from .db import get_conn
from knowa.indexing.chunker import Chunk


def upsert_chunks(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    sql = """
        INSERT INTO chunks (id, page_id, parent_id, chunk_type, content, token_count, embedding, chunk_index, metadata)
        VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s, %s)
        ON CONFLICT (id) DO UPDATE SET
            content     = EXCLUDED.content,
            token_count = EXCLUDED.token_count,
            embedding   = EXCLUDED.embedding
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            for chunk, embedding in zip(chunks, embeddings):
                cur.execute(sql, (
                    chunk.id,
                    chunk.page_id,
                    chunk.parent_id,
                    chunk.chunk_type,
                    chunk.content,
                    chunk.token_count,
                    # pgvector accepts "[1.0, 2.0, ...]"; None means no vector,
                    # which is what parent chunks get — they are fetched by id.
                    str(embedding) if embedding is not None else None,
                    chunk.chunk_index,
                    json.dumps(chunk.metadata),
                ))


def delete_chunks_for_page(page_id: str) -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE page_id = %s", (page_id,))


def search_chunks(
    query_embedding: list[float],
    top_k: int = 5,
    source_id: str | None = None,
) -> list[dict]:
    """Cosine similarity search over child chunks only.

    Children with no vector (cleared by an embedder switch, awaiting re-sync)
    are skipped rather than returned as zero-score hits.
    """
    vec_str = str(query_embedding)
    if source_id:
        sql = """
            SELECT c.id, c.page_id, c.parent_id, c.content, c.token_count,
                   1 - (c.embedding <=> %s::vector) AS score
            FROM chunks c
            JOIN pages p ON p.id = c.page_id
            WHERE c.chunk_type = 'child' AND c.embedding IS NOT NULL AND p.source_id = %s
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        """
        params: tuple = (vec_str, source_id, vec_str, top_k)
    else:
        sql = """
            SELECT id, page_id, parent_id, content, token_count,
                   1 - (embedding <=> %s::vector) AS score
            FROM chunks
            WHERE chunk_type = 'child' AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        params = (vec_str, vec_str, top_k)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def get_token_stats(source_id: str | None = None) -> dict:
    """Return token counts for embedded (child) vs full content (parent) chunks.

    Pass source_id to scope the stats to a single indexed source.
    """
    if source_id:
        sql = """
            SELECT
                COALESCE(SUM(CASE WHEN c.chunk_type='child'  THEN c.token_count ELSE 0 END), 0) AS embedded_tokens,
                COALESCE(SUM(CASE WHEN c.chunk_type='parent' THEN c.token_count ELSE 0 END), 0) AS full_content_tokens,
                COUNT(CASE WHEN c.chunk_type='child'  THEN 1 END) AS child_chunks,
                COUNT(CASE WHEN c.chunk_type='parent' THEN 1 END) AS parent_chunks,
                COUNT(DISTINCT c.page_id) AS total_pages
            FROM chunks c
            JOIN pages p ON p.id = c.page_id
            WHERE p.source_id = %s
        """
        params: tuple = (source_id,)
    else:
        sql = """
            SELECT
                COALESCE(SUM(CASE WHEN chunk_type='child'  THEN token_count ELSE 0 END), 0) AS embedded_tokens,
                COALESCE(SUM(CASE WHEN chunk_type='parent' THEN token_count ELSE 0 END), 0) AS full_content_tokens,
                COUNT(CASE WHEN chunk_type='child'  THEN 1 END) AS child_chunks,
                COUNT(CASE WHEN chunk_type='parent' THEN 1 END) AS parent_chunks,
                COUNT(DISTINCT page_id) AS total_pages
            FROM chunks
        """
        params = ()
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return dict(zip(cols, cur.fetchone()))


def get_parent_chunk(parent_id: str) -> dict | None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, page_id, content, token_count FROM chunks WHERE id = %s",
                (parent_id,)
            )
            row = cur.fetchone()
            if not row:
                return None
            cols = [d[0] for d in cur.description]
            return dict(zip(cols, row))


def get_parent_chunks_batch(parent_ids: list[str]) -> dict[str, dict]:
    """Fetch multiple parent chunks in one query. Returns {id: chunk_dict}."""
    if not parent_ids:
        return {}
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, page_id, content, token_count FROM chunks WHERE id = ANY(%s)",
                (parent_ids,)
            )
            cols = [d[0] for d in cur.description]
            return {row[0]: dict(zip(cols, row)) for row in cur.fetchall()}
