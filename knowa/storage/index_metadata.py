"""Which embedder produced the stored vectors, and whether the runtime one matches.

Vectors from different models (or dimensions) are not comparable. Mixing them
silently corrupts retrieval, and a dimension change makes pgvector reject the
SQL outright. Every index write and every vector query checks compatibility here
first; only a full rebuild may switch the embedder.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

# knowa.storage.db is imported inside functions: it builds Settings on import, and
# `import knowa` (which re-exports EmbeddingMismatchError) must not require env vars.

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmbedderSpec:
    embedder_class: str
    model_name: str | None  # None: legacy index, model was never recorded
    dimensions: int

    def describe(self) -> str:
        model = self.model_name or "unknown (legacy index, no metadata recorded)"
        return f"model={model}, dimensions={self.dimensions}"


class EmbeddingMismatchError(RuntimeError):
    def __init__(self, stored: EmbedderSpec, runtime: EmbedderSpec) -> None:
        self.stored = stored
        self.runtime = runtime
        super().__init__(
            "Embedding configuration mismatch — the index was built with a different embedder.\n"
            f"  Database (index): {stored.describe()}\n"
            f"  Runtime (.env):   {runtime.describe()}\n"
            "Mixing embeddings corrupts retrieval, so this operation was blocked. Fix with ONE of:\n"
            "  1. Revert EMBEDDING_DIMENSIONS / OPENAI_EMBEDDING_MODEL (or your custom embedder)\n"
            "     to match the database.\n"
            "  2. Re-embed everything with the new settings via a full rebuild (asks for confirmation):\n"
            "       knowa index <path> --full\n"
            "       POST /admin/rebuild?full=true&confirm=true"
        )


def assert_compatible(stored: EmbedderSpec | None, runtime: EmbedderSpec) -> None:
    """Raise EmbeddingMismatchError unless runtime vectors are comparable to stored ones."""
    if stored is None:
        return
    model_differs = stored.model_name is not None and stored.model_name != runtime.model_name
    if stored.dimensions != runtime.dimensions or model_differs:
        raise EmbeddingMismatchError(stored, runtime)


def embedder_spec(embedder=None) -> EmbedderSpec:
    """Identity of an embedder. None means the default path driven by .env settings
    (OpenAIEmbedder at index time, embed_query at query time)."""
    if embedder is None:
        from knowa.config import settings
        return EmbedderSpec("OpenAIEmbedder", settings.openai_embedding_model, settings.embedding_dimensions)
    cls = type(embedder).__name__
    return EmbedderSpec(cls, getattr(embedder, "model_name", None) or cls, embedder.dimensions)


def _is_compatible(stored: EmbedderSpec | None, runtime: EmbedderSpec) -> bool:
    try:
        assert_compatible(stored, runtime)
        return True
    except EmbeddingMismatchError:
        return False


def _stored_spec(cur) -> EmbedderSpec | None:
    from knowa.storage.db import embedding_column_dimension

    cur.execute("SELECT EXISTS (SELECT 1 FROM chunks WHERE embedding IS NOT NULL)")
    if not cur.fetchone()[0]:
        return None  # nothing stored: any embedder is fine
    cur.execute(
        "SELECT embedder_class, model_name, dimensions FROM index_metadata WHERE is_active"
    )
    row = cur.fetchone()
    if row:
        return EmbedderSpec(*row)
    # Legacy index built before index_metadata existed: the column type is the only record.
    dim = embedding_column_dimension(cur)
    return EmbedderSpec("unknown", None, dim) if dim else None


def get_stored_spec() -> EmbedderSpec | None:
    """Identity of the embedder behind the stored vectors, or None if none are stored."""
    from knowa.storage.db import get_conn

    with get_conn() as conn:
        with conn.cursor() as cur:
            return _stored_spec(cur)


def check_compatible(runtime: EmbedderSpec) -> None:
    """Raise EmbeddingMismatchError if runtime cannot query or extend the stored vectors."""
    assert_compatible(get_stored_spec(), runtime)


def record_active_embedder(spec: EmbedderSpec) -> None:
    """Make spec the active row, keeping any previous one as inactive history."""
    from knowa.storage.db import get_conn

    with get_conn() as conn:
        with conn.cursor() as cur:
            _record_active(cur, spec)


def _record_active(cur, spec: EmbedderSpec) -> None:
    cur.execute(
        "SELECT model_name, dimensions FROM index_metadata WHERE is_active FOR UPDATE"
    )
    if cur.fetchone() == (spec.model_name, spec.dimensions):
        return
    cur.execute(
        "UPDATE index_metadata SET is_active = FALSE, deactivated_at = NOW() "
        "WHERE is_active"
    )
    cur.execute(
        "INSERT INTO index_metadata (embedder_class, model_name, dimensions) "
        "VALUES (%s, %s, %s)",
        (spec.embedder_class, spec.model_name, spec.dimensions),
    )


def prepare_incremental_index(spec: EmbedderSpec) -> None:
    """Gate for any non-rebuild write. Blocks on mismatch; on an empty index, sizes
    the column for spec and records it as the first configuration."""
    from knowa.storage.db import get_conn, resize_embedding_column

    with get_conn() as conn:
        with conn.cursor() as cur:
            stored = _stored_spec(cur)
            assert_compatible(stored, spec)
            if stored is None:
                resize_embedding_column(cur, spec.dimensions)
    record_active_embedder(spec)


def prepare_full_rebuild(spec: EmbedderSpec) -> None:
    """Make the index ready to be re-embedded with spec.

    On an embedder switch every stored vector is invalid, not just the rebuilt
    source's: all embeddings are cleared and every source's sync time reset, so
    each source re-embeds fully on its next sync. The caller records spec again
    once the rebuild completes.

    On a switch, spec is recorded in the same transaction as the clear and resize.
    A rebuild that dies midway (source API error, Ctrl-C) then leaves metadata that
    still describes the column, so reverting .env cannot slip old-dimension
    vectors past the check.
    """
    from knowa.storage.db import get_conn, resize_embedding_column

    with get_conn() as conn:
        with conn.cursor() as cur:
            stored = _stored_spec(cur)
            if not _is_compatible(stored, spec):
                logger.warning(
                    "Switching embedder (%s) → (%s): clearing all embeddings; "
                    "every source re-embeds on its next sync.",
                    stored.describe(), spec.describe(),
                )
                cur.execute("UPDATE chunks SET embedding = NULL WHERE embedding IS NOT NULL")
                cur.execute("UPDATE sync_state SET last_synced_at = NULL")
                _record_active(cur, spec)
            resize_embedding_column(cur, spec.dimensions)
