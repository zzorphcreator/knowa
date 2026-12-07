"""
Integration tests for embedder-configuration validation.
Requires PostgreSQL with pgvector (see conftest.py). No OpenAI calls — a fake
embedder produces deterministic vectors.
"""
import pytest
from datetime import datetime, timezone

from knowa.config import settings
from knowa.connectors.base import WikiPage, WikiSource
from knowa.exceptions import EmbeddingMismatchError
from knowa.indexing.pipeline import (
    clear_all_sources,
    run_full_rebuild,
    run_incremental_sync,
)
from knowa.retrieval.hybrid import retrieve
from knowa.storage.db import (
    adjust_embedding_column,
    get_conn,
    get_embedding_column_dimension,
)
from knowa.storage.index_metadata import get_active_metadata, list_metadata_history
from knowa.storage.sync_store import get_last_synced


DIMS = int(settings.embedding_dimensions)
OTHER_DIMS = 8 if DIMS != 8 else 9


class FakeEmbedder:
    def __init__(self, model_name="fake-model", dimensions=None):
        self.model_name = model_name
        self.dimensions = DIMS if dimensions is None else dimensions

    def embed(self, texts):
        return [
            [0.25 + (i % 8) * 0.05 for _ in range(self.dimensions)]
            for i, _ in enumerate(texts)
        ]


class StubSource(WikiSource):
    def __init__(self, pages, source_id="stub-source"):
        self._pages = list(pages)
        self._source_id = source_id

    @property
    def source_type(self):
        return "stub"

    @property
    def source_id(self):
        return self._source_id

    def fetch_all_pages(self):
        return iter(self._pages)

    def fetch_page(self, page_id):
        for page in self._pages:
            if page.id == page_id:
                return page
        raise KeyError(page_id)

    def get_changed_since(self, since):
        return iter([])

    def get_deleted_since(self, since):
        return iter([])


def _page(page_id, content=None):
    return WikiPage(
        id=page_id,
        title=f"Title {page_id}",
        content=content or (
            f"Document {page_id} describes the refund policy and the pricing "
            f"tiers in detail, including gross margin notes for reviewers. "
            f"Additional paragraph to give the chunker enough tokens to work with."
        ),
        url=None,
        last_edited_at=datetime(2024, 1, 15, tzinfo=timezone.utc),
        source_type="stub",
        source_id="stub-source",
    )


def _chunk_count():
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks")
            return cur.fetchone()[0]


def _clear_metadata():
    """Simulate a legacy DB that predates the index_metadata table rows."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM index_metadata")


@pytest.fixture(autouse=True)
def _restore_column_dimension():
    """Some tests resize chunks.embedding — restore it so other test modules
    (which embed with settings.embedding_dimensions) keep passing."""
    original = get_embedding_column_dimension()
    yield
    current = get_embedding_column_dimension()
    if original is not None and current != original:
        adjust_embedding_column(original)


# ── first index run records metadata ──────────────────────────────────────────

def test_first_index_records_metadata():
    stats = run_incremental_sync(
        StubSource([_page("p1"), _page("p2")]),
        embedder=FakeEmbedder("fake-a"),
    )
    assert stats["indexed"] == 2
    assert _chunk_count() > 0

    active = get_active_metadata()
    assert active is not None and active.is_active is True
    assert (active.embedder_class, active.model_name, active.dimensions) == (
        "FakeEmbedder", "fake-a", DIMS,
    )


# ── incremental blocks on mismatch, before writing ────────────────────────────

def test_incremental_blocked_on_dimension_mismatch():
    run_incremental_sync(StubSource([_page("p1")]), embedder=FakeEmbedder("fake-a"))
    before_count = _chunk_count()
    before_synced = get_last_synced("stub-source")

    with pytest.raises(EmbeddingMismatchError) as excinfo:
        run_incremental_sync(
            StubSource([_page("p1"), _page("p2")]),
            embedder=FakeEmbedder("fake-a", OTHER_DIMS),
        )

    assert excinfo.value.differing == ("dimensions",)
    assert str(DIMS) in str(excinfo.value)
    assert str(OTHER_DIMS) in str(excinfo.value)
    assert _chunk_count() == before_count  # nothing written
    assert get_last_synced("stub-source") == before_synced  # sync state untouched


def test_incremental_blocked_on_model_mismatch_same_dim():
    run_incremental_sync(StubSource([_page("p1")]), embedder=FakeEmbedder("fake-a"))
    before_count = _chunk_count()

    with pytest.raises(EmbeddingMismatchError) as excinfo:
        run_incremental_sync(
            StubSource([_page("p1")]), embedder=FakeEmbedder("fake-b")
        )

    assert excinfo.value.differing == ("model",)
    assert _chunk_count() == before_count


# ── legacy vector(N) fallback ─────────────────────────────────────────────────

def test_legacy_vector_fallback_blocks_dim_mismatch():
    run_incremental_sync(StubSource([_page("p1")]), embedder=FakeEmbedder("fake-a"))
    _clear_metadata()  # simulate a pre-metadata database

    with pytest.raises(EmbeddingMismatchError) as excinfo:
        run_incremental_sync(
            StubSource([_page("p1")]), embedder=FakeEmbedder("fake-a", OTHER_DIMS)
        )

    assert excinfo.value.legacy is True
    assert excinfo.value.db_model == "unknown"
    assert excinfo.value.db_dimensions == get_embedding_column_dimension()


def test_legacy_vector_fallback_allows_matching_dim_and_adopts():
    run_incremental_sync(StubSource([_page("p1")]), embedder=FakeEmbedder("fake-a"))
    _clear_metadata()  # simulate a pre-metadata database

    # Matching dims pass even though the model is unknowable for legacy data.
    stats = run_incremental_sync(
        StubSource([_page("p1")]), embedder=FakeEmbedder("adopted-model")
    )
    assert stats["errors"] == 0

    # The runtime config is adopted so future changes are caught.
    active = get_active_metadata()
    assert (active.model_name, active.dimensions) == ("adopted-model", DIMS)


# ── recovery via full=True ────────────────────────────────────────────────────

def test_full_rebuild_recovers_and_overwrites_metadata():
    run_incremental_sync(StubSource([_page("p1")]), embedder=FakeEmbedder("fake-a"))

    stats = run_full_rebuild(
        StubSource([_page("p1"), _page("p2")]),
        embedder=FakeEmbedder("fake-b", OTHER_DIMS),
    )
    assert stats["indexed"] == 2
    assert get_embedding_column_dimension() == OTHER_DIMS

    active = get_active_metadata()
    assert (active.embedder_class, active.model_name, active.dimensions) == (
        "FakeEmbedder", "fake-b", OTHER_DIMS,
    )

    # Old version retained for audit history.
    history = list_metadata_history()
    assert len(history) == 2
    old = [h for h in history if not h.is_active][0]
    assert (old.model_name, old.dimensions) == ("fake-a", DIMS)


def test_cleared_index_accepts_new_config_without_full():
    run_incremental_sync(StubSource([_page("p1")]), embedder=FakeEmbedder("fake-a"))
    clear_all_sources()
    assert _chunk_count() == 0

    stats = run_incremental_sync(
        StubSource([_page("p1")]), embedder=FakeEmbedder("fake-b", OTHER_DIMS)
    )
    assert stats["indexed"] == 1
    assert get_embedding_column_dimension() == OTHER_DIMS
    active = get_active_metadata()
    assert (active.model_name, active.dimensions) == ("fake-b", OTHER_DIMS)


# ── retrieval validates before querying ───────────────────────────────────────

def test_retrieve_validates_before_query():
    run_incremental_sync(StubSource([_page("p1")]), embedder=FakeEmbedder("fake-a"))

    with pytest.raises(EmbeddingMismatchError):
        retrieve("refund policy", embedder=FakeEmbedder("fake-a", OTHER_DIMS))

    chunks = retrieve("refund policy", embedder=FakeEmbedder("fake-a"))
    assert isinstance(chunks, list)
