import json
from datetime import datetime

from .db import get_conn
from knowa.connectors.base import WikiPage


def upsert_page(page: WikiPage) -> None:
    sql = """
        INSERT INTO pages (id, source_id, source_type, title, url, content, metadata, last_edited_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (id) DO UPDATE SET
            title          = EXCLUDED.title,
            url            = EXCLUDED.url,
            content        = EXCLUDED.content,
            metadata       = EXCLUDED.metadata,
            last_edited_at = EXCLUDED.last_edited_at,
            indexed_at     = NOW()
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (
                page.id,
                page.source_id,
                page.source_type,
                page.title,
                page.url,
                page.content,
                json.dumps(page.metadata),
                page.last_edited_at,
            ))


def delete_page(page_id: str) -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM pages WHERE id = %s", (page_id,))


def search_pages(query: str, limit: int = 3, source_id: str | None = None) -> list[dict]:
    """Full-text search on page titles and content using stored fts_vector index."""
    tsq = "plainto_tsquery('english', %s)"
    if source_id:
        sql = f"""
            SELECT id, title, url, source_type,
                   ts_rank(fts_vector, {tsq}) AS rank
            FROM pages
            WHERE fts_vector @@ {tsq}
              AND source_id = %s
            ORDER BY rank DESC
            LIMIT %s
        """
        params: tuple = (query, query, source_id, limit)
    else:
        sql = f"""
            SELECT id, title, url, source_type,
                   ts_rank(fts_vector, {tsq}) AS rank
            FROM pages
            WHERE fts_vector @@ {tsq}
            ORDER BY rank DESC
            LIMIT %s
        """
        params = (query, query, limit)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def list_pages_by_source() -> list[dict]:
    """Return all pages with child chunk counts, ordered by source_type then title."""
    sql = """
        SELECT
            p.id, p.title, p.url, p.source_type, p.source_id,
            p.last_edited_at, p.indexed_at,
            COUNT(c.id) FILTER (WHERE c.chunk_type = 'child') AS chunk_count
        FROM pages p
        LEFT JOIN chunks c ON c.page_id = p.id
        GROUP BY p.id, p.title, p.url, p.source_type, p.source_id, p.last_edited_at, p.indexed_at
        ORDER BY p.source_type, p.title
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            cols = [d[0] for d in cur.description]
            rows = []
            for row in cur.fetchall():
                d = dict(zip(cols, row))
                for key in ("last_edited_at", "indexed_at"):
                    if d.get(key):
                        d[key] = d[key].isoformat()
                rows.append(d)
            return rows


def get_page_ids_by_source(source_id: str) -> list[str]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM pages WHERE source_id = %s", (source_id,))
            return [row[0] for row in cur.fetchall()]


def get_page_by_id(page_id: str) -> dict | None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, title, url, content, source_type, metadata FROM pages WHERE id = %s",
                (page_id,)
            )
            row = cur.fetchone()
            if not row:
                return None
            cols = [d[0] for d in cur.description]
            return dict(zip(cols, row))


def get_pages_by_ids(page_ids: list[str]) -> dict[str, dict]:
    """Fetch multiple pages in one query, truncating content at 1000 chars. Returns {id: page_dict}."""
    if not page_ids:
        return {}
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, title, url, LEFT(content, 1000) AS content, source_type, metadata"
                " FROM pages WHERE id = ANY(%s)",
                (page_ids,)
            )
            cols = [d[0] for d in cur.description]
            return {row[0]: dict(zip(cols, row)) for row in cur.fetchall()}
