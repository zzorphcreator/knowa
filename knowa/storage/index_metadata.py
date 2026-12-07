"""Persistence and enforcement of the index's embedder configuration.

The ``index_metadata`` table records which ``(embedder_class, model_name,
dimensions)`` the vectors in ``chunks`` were built with. Exactly one row is
active; superseded rows stay in the table with ``is_active = FALSE`` as an
audit history.

Enforcement rules (see also :class:`knowa.exceptions.EmbeddingMismatchError`):

- Empty index (no rows in ``chunks``): no constraint — anything may be
  indexed or queried. This also covers a cleared index being rebuilt with a
  new configuration.
- Active metadata row present: the runtime ``(model_name, dimensions)`` must
  match it, otherwise validation raises before any chunk is written or any
  vector query runs.
- No metadata but chunks exist (legacy index predating this table): the
  dimension is detected from the ``chunks.embedding vector(N)`` column type
  via ``format_type(atttypid, atttypmod)``. Only the dimension is enforced —
  the legacy model is unknowable, so a same-dimension model difference cannot
  be detected and is adopted on the next successful index run.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from psycopg2.errors import UndefinedTable

from knowa.config import settings
from knowa.exceptions import EmbeddingMismatchError
from knowa.storage.db import (
    adjust_embedding_column,
    get_conn,
    get_embedding_column_dimension,
)

logger = logging.getLogger(__name__)

UNKNOWN = "unknown"


@dataclass
class IndexMetadata:
    id: int | None
    embedder_class: str
    model_name: str
    dimensions: int
    is_active: bool
    created_at: datetime | None = None
    legacy: bool = False  # True when inferred from vector(N), not a stored row


def runtime_embedder_info(embedder=None) -> tuple[str, str, int]:
    """Return the runtime ``(embedder_class, model_name, dimensions)``.

    ``embedder=None`` means the default settings-driven OpenAI configuration
    (the legacy ``knowa.indexing.embedder`` module functions and every API/CLI
    path that does not take an explicit embedder). Custom embedders should
    expose ``model_name``; without it the model records as ``"unknown"`` and
    only the dimension can be meaningfully enforced for that index.
    """
    if embedder is None:
        return (
            "OpenAIEmbedder",
            settings.openai_embedding_model,
            int(settings.embedding_dimensions),
        )
    embedder_class = type(embedder).__name__
    model = getattr(embedder, "model_name", None)
    if not isinstance(model, str) or not model:
        legacy_attr = getattr(embedder, "_model", None)
        model = legacy_attr if isinstance(legacy_attr, str) and legacy_attr else UNKNOWN
    dimensions = getattr(embedder, "dimensions", None)
    if dimensions is None:
        dimensions = settings.embedding_dimensions
    return (embedder_class, model, int(dimensions))


def get_active_metadata() -> IndexMetadata | None:
    """Return the active index_metadata row, or None when there is none.

    A missing table (migrations not yet applied) is treated as "no metadata".
    """
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, embedder_class, model_name, dimensions, is_active, created_at"
                    " FROM index_metadata WHERE is_active ORDER BY id DESC LIMIT 1"
                )
                row = cur.fetchone()
    except UndefinedTable:
        return None
    if not row:
        return None
    return IndexMetadata(
        id=row[0],
        embedder_class=row[1],
        model_name=row[2],
        dimensions=row[3],
        is_active=row[4],
        created_at=row[5],
    )


def list_metadata_history(limit: int = 50) -> list[IndexMetadata]:
    """Return stored metadata rows, newest first (active row included)."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, embedder_class, model_name, dimensions, is_active, created_at"
                    " FROM index_metadata ORDER BY id DESC LIMIT %s",
                    (limit,),
                )
                rows = cur.fetchall()
    except UndefinedTable:
        return []
    return [
        IndexMetadata(
            id=r[0],
            embedder_class=r[1],
            model_name=r[2],
            dimensions=r[3],
            is_active=r[4],
            created_at=r[5],
        )
        for r in rows
    ]


def record_active_metadata(
    embedder_class: str, model_name: str, dimensions: int
) -> IndexMetadata:
    """Make ``(embedder_class, model_name, dimensions)`` the active config.

    The previous active row (if any and different) is deactivated but retained
    for audit history. Recording the already-active config is a no-op so
    routine index runs do not spam the history.
    """
    active = get_active_metadata()
    if (
        active is not None
        and (active.embedder_class, active.model_name, active.dimensions)
        == (embedder_class, model_name, dimensions)
    ):
        return active

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE index_metadata SET is_active = FALSE WHERE is_active")
            cur.execute(
                "INSERT INTO index_metadata (embedder_class, model_name, dimensions, is_active)"
                " VALUES (%s, %s, %s, TRUE) RETURNING id, created_at",
                (embedder_class, model_name, dimensions),
            )
            new_id, created_at = cur.fetchone()

    if active is not None:
        logger.warning(
            "Active embedder config changed (%s/%s/%d) → (%s/%s/%d); "
            "previous row retained for audit.",
            active.embedder_class, active.model_name, active.dimensions,
            embedder_class, model_name, dimensions,
        )
    else:
        logger.info(
            "Recording index embedder config: %s/%s/%d.",
            embedder_class, model_name, dimensions,
        )
    return IndexMetadata(
        id=new_id,
        embedder_class=embedder_class,
        model_name=model_name,
        dimensions=dimensions,
        is_active=True,
        created_at=created_at,
    )


def record_runtime_metadata(embedder=None) -> IndexMetadata:
    """Record the runtime embedder config as active (no-op if identical)."""
    embedder_class, model_name, dimensions = runtime_embedder_info(embedder)
    return record_active_metadata(embedder_class, model_name, dimensions)


def chunks_exist() -> bool:
    """Return True when the chunks table holds at least one row."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM chunks LIMIT 1")
                return cur.fetchone() is not None
    except UndefinedTable:
        return False


def detect_column_dimension() -> int | None:
    """Return the N of the ``chunks.embedding vector(N)`` column, if known."""
    try:
        return get_embedding_column_dimension()
    except UndefinedTable:
        return None


def validate_embedding_compat(embedder=None) -> IndexMetadata | None:
    """Validate the runtime embedder against the stored index config.

    Returns the effective stored metadata (active row, legacy-inferred row,
    or None when the index is empty and unconstrained). Raises
    :class:`EmbeddingMismatchError` on mismatch. Read-only: never writes.
    """
    runtime_class, runtime_model, runtime_dims = runtime_embedder_info(embedder)

    if not chunks_exist():
        return None

    stored = get_active_metadata()
    if stored is not None:
        if stored.model_name == runtime_model and stored.dimensions == runtime_dims:
            return stored
        raise EmbeddingMismatchError(
            db_model=stored.model_name,
            db_dimensions=stored.dimensions,
            db_embedder=stored.embedder_class,
            runtime_model=runtime_model,
            runtime_dimensions=runtime_dims,
            runtime_embedder=runtime_class,
        )

    # Legacy DB fallback: metadata table empty but chunks exist — detect the
    # dimension from the pgvector column type. The model is unknowable, so
    # only the dimension is enforced here.
    legacy_dim = detect_column_dimension()
    if legacy_dim is None:
        logger.warning(
            "index_metadata is empty and chunks.embedding has no detectable "
            "vector(N) dimension; skipping embedding validation."
        )
        return None
    if legacy_dim != runtime_dims:
        raise EmbeddingMismatchError(
            db_model=UNKNOWN,
            db_dimensions=legacy_dim,
            db_embedder=UNKNOWN,
            runtime_model=runtime_model,
            runtime_dimensions=runtime_dims,
            runtime_embedder=runtime_class,
            legacy=True,
        )
    logger.info(
        "Legacy index detected (index_metadata empty, chunks.embedding is vector(%d)); "
        "model check skipped, dimension matches.",
        legacy_dim,
    )
    return IndexMetadata(
        id=None,
        embedder_class=UNKNOWN,
        model_name=UNKNOWN,
        dimensions=legacy_dim,
        is_active=False,
        legacy=True,
    )


def align_empty_index_column(dimensions: int) -> bool:
    """Resize ``chunks.embedding`` to ``vector(dimensions)`` when safe.

    Only acts when the index holds no chunks (fresh DB or cleared index), so
    no stored embedding is ever lost. Returns True when the column was altered.
    """
    if chunks_exist():
        return False
    current = detect_column_dimension()
    if current is None or current == dimensions:
        return False
    logger.info(
        "Empty index: aligning chunks.embedding vector(%d) → vector(%d).",
        current, dimensions,
    )
    return adjust_embedding_column(dimensions)
