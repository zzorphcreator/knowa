from datetime import datetime

from .db import get_conn


def get_last_synced(source_id: str) -> datetime | None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT last_synced_at FROM sync_state WHERE source_id = %s",
                (source_id,)
            )
            row = cur.fetchone()
            return row[0] if row else None


def set_last_synced(
    source_id: str,
    source_type: str,
    synced_at: datetime,
    label: str | None = None,
) -> None:
    sql = """
        INSERT INTO sync_state (source_id, source_type, last_synced_at, label)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (source_id) DO UPDATE SET
            last_synced_at = EXCLUDED.last_synced_at,
            source_type    = EXCLUDED.source_type,
            label          = COALESCE(EXCLUDED.label, sync_state.label)
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (source_id, source_type, synced_at, label))


def list_sources() -> list[dict]:
    """Return all indexed sources with page/chunk counts and last sync time."""
    sql = """
        SELECT
            p.source_type,
            p.source_id,
            ss.label,
            ss.last_synced_at,
            COUNT(DISTINCT p.id)                              AS page_count,
            COUNT(c.id) FILTER (WHERE c.chunk_type = 'child') AS chunk_count
        FROM pages p
        LEFT JOIN sync_state ss ON ss.source_id = p.source_id
        LEFT JOIN chunks c ON c.page_id = p.id
        GROUP BY p.source_type, p.source_id, ss.label, ss.last_synced_at
        ORDER BY p.source_type, p.source_id
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            cols = [d[0] for d in cur.description]
            rows = []
            for row in cur.fetchall():
                d = dict(zip(cols, row))
                if d.get("last_synced_at"):
                    d["last_synced_at"] = d["last_synced_at"].strftime("%Y-%m-%d %H:%M")
                rows.append(d)
            return rows


def resolve_source_id(label_or_id: str) -> str | None:
    """Return the source_id for a given label or pass through a raw source_id.

    Checks label first; if no match, verifies the input exists as a source_id.
    Returns None if neither matches any known source.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT source_id FROM sync_state WHERE label = %s LIMIT 1",
                (label_or_id,)
            )
            row = cur.fetchone()
            if row:
                return row[0]
            cur.execute(
                "SELECT source_id FROM sync_state WHERE source_id = %s LIMIT 1",
                (label_or_id,)
            )
            row = cur.fetchone()
            return row[0] if row else None
