import logging
import re
import time
import psycopg2
import psycopg2.pool
from contextlib import contextmanager
from knowa.config import settings

logger = logging.getLogger(__name__)

_pool: psycopg2.pool.ThreadedConnectionPool | None = None


def get_pool() -> psycopg2.pool.ThreadedConnectionPool:
    global _pool
    if _pool is None:
        _pool = psycopg2.pool.ThreadedConnectionPool(
            minconn=2,
            maxconn=10,
            dsn=settings.database_url,
        )
    return _pool


_CONNECT_RETRIES = 5
_CONNECT_RETRY_DELAY = 3  # seconds between attempts


def _checkout_live_conn(pool: psycopg2.pool.ThreadedConnectionPool):
    """Get a live connection, retrying on stale connections and transient DB errors."""
    last_err: Exception | None = None
    for attempt in range(_CONNECT_RETRIES):
        if attempt > 0:
            logger.warning(
                "Database connection attempt %d/%d failed: %s — retrying in %ds",
                attempt, _CONNECT_RETRIES, last_err, _CONNECT_RETRY_DELAY,
            )
            time.sleep(_CONNECT_RETRY_DELAY)

        conn = None
        try:
            conn = pool.getconn()
            if conn.closed:
                raise psycopg2.InterfaceError("connection already closed")
            conn.cursor().execute("SELECT 1")
            conn.rollback()
            return conn
        except Exception as exc:
            last_err = exc
            if conn is not None:
                try:
                    pool.putconn(conn, close=True)
                except Exception:
                    pass

    raise psycopg2.OperationalError(
        f"Could not obtain a live database connection after {_CONNECT_RETRIES} attempts: {last_err}"
    )


@contextmanager
def get_conn():
    pool = get_pool()
    conn = _checkout_live_conn(pool)
    try:
        yield conn
        conn.commit()
    except Exception:
        if not conn.closed:
            conn.rollback()
        raise
    finally:
        pool.putconn(conn, close=conn.closed)


def run_migrations(migrations_dir: str = "migrations") -> None:
    import os
    files = sorted(
        f for f in os.listdir(migrations_dir) if f.endswith(".sql")
    )
    with get_conn() as conn:
        with conn.cursor() as cur:
            for filename in files:
                path = os.path.join(migrations_dir, filename)
                with open(path) as f:
                    cur.execute(f.read())
    ensure_embedding_dimension()


def ensure_embedding_dimension() -> None:
    """Alter chunks.embedding column type if EMBEDDING_DIMENSIONS has changed.

    Changing dimensions after initial indexing clears all stored embeddings —
    a full rebuild is required afterwards.
    """
    dim = settings.embedding_dimensions
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'chunks'::regclass "
                "  AND attname = 'embedding' AND attnum > 0"
            )
            row = cur.fetchone()
            if not row:
                return
            m = re.search(r'vector\((\d+)\)', row[0] or "")
            if not m or int(m.group(1)) == dim:
                return
            old_dim = int(m.group(1))
            logger.warning(
                "Embedding dimension changed %d → %d. "
                "Clearing all embeddings — run a full rebuild to re-index.",
                old_dim, dim,
            )
            cur.execute("DROP INDEX IF EXISTS idx_chunks_embedding")
            cur.execute("DROP INDEX IF EXISTS idx_chunks_embedding_child")
            cur.execute(
                f"ALTER TABLE chunks ALTER COLUMN embedding "
                f"TYPE vector({dim}) USING NULL"
            )
            _create_vector_index(cur)


def _create_vector_index(cur) -> None:
    """Create the partial vector index over child chunks. Mirrors 004_vector_index.sql.

    Must stay in sync with that migration. This used to recreate a non-partial
    ivfflat index with a hardcoded lists=100, which put the parent chunks' vectors
    into the index and starved every probe — see CLAUDE.md "Known issues".
    """
    cur.execute("SELECT 1 FROM pg_am WHERE amname = 'hnsw'")
    if cur.fetchone():
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_embedding_child ON chunks "
            "USING hnsw (embedding vector_cosine_ops) WHERE chunk_type = 'child'"
        )
        return

    cur.execute("SELECT COUNT(*) FROM chunks WHERE chunk_type = 'child'")
    n_children = (cur.fetchone() or [0])[0] or 0
    n_lists = max(1, min(n_children // 1000, 1000))
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_chunks_embedding_child ON chunks "
        f"USING ivfflat (embedding vector_cosine_ops) WITH (lists = {n_lists}) "
        "WHERE chunk_type = 'child'"
    )
