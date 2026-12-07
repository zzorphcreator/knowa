"""
Integration tests: embedder metadata persisted in index_metadata and enforced on
index and query. Real PostgreSQL + pgvector; deterministic fake embedders, no OpenAI.
"""
import hashlib
import shutil

import pytest

from knowa import EmbeddingMismatchError, KnowledgeBase
from knowa.config import settings
from knowa.storage.db import embedding_column_dimension, get_conn, resize_embedding_column, run_migrations
from knowa.storage.index_metadata import EmbedderSpec, get_stored_spec


class FakeEmbedder:
    def __init__(self, model_name: str, dimensions: int) -> None:
        self.model_name = model_name
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            seed = hashlib.sha256(f"{self.model_name}:{text}".encode()).digest()
            out.append([0.01 + seed[i % len(seed)] / 255 for i in range(self.dimensions)])
        return out


SMALL = FakeEmbedder("fake-small", 1536)
SMALL_OTHER_MODEL = FakeEmbedder("fake-other", 1536)
TINY = FakeEmbedder("fake-tiny", 384)


@pytest.fixture(autouse=True)
def reset_embedding_column(db_conn):
    """Tests resize chunks.embedding; leave it as other integration tests expect."""
    yield
    with db_conn.cursor() as cur:
        resize_embedding_column(cur, settings.embedding_dimensions)


@pytest.fixture
def docs_a(tmp_path, fixture_path):
    d = (tmp_path / "a").resolve()
    d.mkdir()
    shutil.copy(f"{fixture_path}/faq_page.md", d)
    return str(d)


@pytest.fixture
def docs_b(tmp_path, fixture_path):
    d = (tmp_path / "b").resolve()
    d.mkdir()
    shutil.copy(f"{fixture_path}/pricing_page.md", d)
    return str(d)


def _metadata_rows():
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT embedder_class, model_name, dimensions, is_active "
                "FROM index_metadata ORDER BY id"
            )
            return cur.fetchall()


def _embedded_chunk_count(source_id: str | None = None) -> int:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM chunks c JOIN pages p ON p.id = c.page_id "
                "WHERE c.embedding IS NOT NULL AND (%s::text IS NULL OR p.source_id = %s)",
                (source_id, source_id),
            )
            return cur.fetchone()[0]


def _column_dim() -> int:
    with get_conn() as conn:
        with conn.cursor() as cur:
            return embedding_column_dimension(cur)


# ── persistence ──────────────────────────────────────────────────────────────

def test_first_index_records_embedder_metadata(docs_a):
    KnowledgeBase(embedder=SMALL).index(docs_a)

    assert _metadata_rows() == [("FakeEmbedder", "fake-small", 1536, True)]


def test_first_index_sizes_column_for_embedder(docs_a):
    KnowledgeBase(embedder=TINY).index(docs_a)

    assert _column_dim() == 384
    assert _embedded_chunk_count() > 0


def test_startup_migrations_never_touch_stored_vectors(docs_a):
    KnowledgeBase(embedder=TINY).index(docs_a)  # column differs from EMBEDDING_DIMENSIONS
    before = _embedded_chunk_count()

    run_migrations()

    assert _column_dim() == 384
    assert _embedded_chunk_count() == before


# ── incremental index blocked on mismatch ─────────────────────────────────────

def test_incremental_index_blocked_on_dimension_mismatch(docs_a, docs_b):
    KnowledgeBase(embedder=SMALL).index(docs_a)
    before = _embedded_chunk_count()

    with pytest.raises(EmbeddingMismatchError) as exc_info:
        KnowledgeBase(embedder=TINY).index(docs_b)

    assert exc_info.value.stored == EmbedderSpec("FakeEmbedder", "fake-small", 1536)
    assert exc_info.value.runtime.dimensions == 384
    assert _embedded_chunk_count() == before
    assert _embedded_chunk_count(docs_b) == 0
    assert _column_dim() == 1536


def test_incremental_index_blocked_on_same_dimension_different_model(docs_a, docs_b):
    KnowledgeBase(embedder=SMALL).index(docs_a)

    with pytest.raises(EmbeddingMismatchError) as exc_info:
        KnowledgeBase(embedder=SMALL_OTHER_MODEL).index(docs_b)

    assert "fake-small" in str(exc_info.value) and "fake-other" in str(exc_info.value)
    assert _embedded_chunk_count(docs_b) == 0


# ── queries ──────────────────────────────────────────────────────────────────

def test_retrieve_and_get_context_blocked_on_mismatch(docs_a):
    KnowledgeBase(embedder=SMALL).index(docs_a)
    kb = KnowledgeBase(embedder=TINY)

    with pytest.raises(EmbeddingMismatchError):
        kb.retrieve("refund policy")
    with pytest.raises(EmbeddingMismatchError):
        kb.get_context("refund policy")


def test_retrieve_works_with_matching_embedder(docs_a):
    kb = KnowledgeBase(embedder=SMALL)
    kb.index(docs_a)

    assert any(c.retrieval_type == "vector" for c in kb.retrieve("refund policy"))


# ── legacy index (no metadata row) ────────────────────────────────────────────

def _make_legacy(docs: str) -> None:
    """An index built before index_metadata existed: vectors, but no row."""
    KnowledgeBase(embedder=SMALL).index(docs)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE index_metadata")


def test_legacy_index_dimension_read_from_vector_column(docs_a):
    _make_legacy(docs_a)

    assert get_stored_spec() == EmbedderSpec("unknown", None, 1536)


def test_legacy_index_blocks_dimension_mismatch(docs_a, docs_b):
    _make_legacy(docs_a)

    with pytest.raises(EmbeddingMismatchError) as exc_info:
        KnowledgeBase(embedder=TINY).index(docs_b)
    assert "legacy" in str(exc_info.value)


def test_legacy_index_adopts_compatible_embedder(docs_a, docs_b):
    _make_legacy(docs_a)

    KnowledgeBase(embedder=SMALL).index(docs_b)

    assert _metadata_rows() == [("FakeEmbedder", "fake-small", 1536, True)]


# ── recovery via full rebuild ─────────────────────────────────────────────────

def test_full_rebuild_switches_embedder_and_keeps_history(docs_a, docs_b):
    KnowledgeBase(embedder=SMALL).index(docs_a)
    KnowledgeBase(embedder=SMALL).index(docs_b)
    kb = KnowledgeBase(embedder=TINY)

    stats = kb.index(docs_a, full=True)

    assert stats["errors"] == 0
    assert _column_dim() == 384
    assert _metadata_rows() == [
        ("FakeEmbedder", "fake-small", 1536, False),
        ("FakeEmbedder", "fake-tiny", 384, True),
    ]
    assert _embedded_chunk_count(docs_a) > 0
    assert kb.retrieve("refund policy")  # queries work again


def test_full_rebuild_invalidates_other_sources_until_they_resync(docs_a, docs_b):
    KnowledgeBase(embedder=SMALL).index(docs_a)
    KnowledgeBase(embedder=SMALL).index(docs_b)
    kb = KnowledgeBase(embedder=TINY)

    kb.index(docs_a, full=True)

    # B's old vectors are gone and never surface as vector hits meanwhile ...
    assert _embedded_chunk_count(docs_b) == 0
    hits = [c for c in kb.retrieve("gross margin Pro plan") if c.retrieval_type == "vector"]
    assert all(c.source_id != docs_b for c in hits)
    # ... and its next plain sync re-embeds every page.
    stats = kb.index(docs_b)
    assert stats["full_rebuild"] is True
    assert _embedded_chunk_count(docs_b) > 0


def test_same_dimension_model_switch_via_full_rebuild(docs_a):
    KnowledgeBase(embedder=SMALL).index(docs_a)

    KnowledgeBase(embedder=SMALL_OTHER_MODEL).index(docs_a, full=True)

    assert get_stored_spec() == EmbedderSpec("FakeEmbedder", "fake-other", 1536)
    KnowledgeBase(embedder=SMALL_OTHER_MODEL).retrieve("refund policy")  # no mismatch


def test_emptied_index_accepts_new_embedder(docs_a):
    from knowa.indexing.pipeline import clear_all_sources

    KnowledgeBase(embedder=SMALL).index(docs_a)
    clear_all_sources()

    KnowledgeBase(embedder=TINY).index(docs_a)

    assert _column_dim() == 384
    assert [r[1:] for r in _metadata_rows()] == [("fake-small", 1536, False), ("fake-tiny", 384, True)]


def test_interrupted_switching_rebuild_keeps_metadata_consistent_with_column(docs_a, fixture_path):
    """A source failing mid-rebuild (e.g. a Notion API error) must not leave metadata
    naming the old dimension: reverting .env would then pass the check and crash SQL."""
    from knowa.connectors.local import LocalDirectoryConnector
    from knowa.indexing.pipeline import run_full_rebuild

    shutil.copy(f"{fixture_path}/handbook_page.md", docs_a)
    KnowledgeBase(embedder=SMALL).index(docs_a)

    class FailsAfterFirstPage(LocalDirectoryConnector):
        def fetch_all_pages(self):
            pages = super().fetch_all_pages()
            yield next(pages)
            raise RuntimeError("source API went away")

    with pytest.raises(RuntimeError):
        run_full_rebuild(FailsAfterFirstPage(docs_a), embedder=TINY)

    assert get_stored_spec().dimensions == _column_dim() == 384
    with pytest.raises(EmbeddingMismatchError):
        KnowledgeBase(embedder=SMALL).retrieve("refund policy")  # reverted .env is refused
