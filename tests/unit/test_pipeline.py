"""Unit tests for indexing/pipeline — DB and graph backend are mocked."""
import os
import sys
from contextlib import contextmanager
from unittest.mock import MagicMock, patch, call

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

# spaCy is an optional heavy dep; stub it so pipeline imports cleanly without it.
# Import the real package when present — a bare `"spacy" not in sys.modules` check would
# install the mock whenever spacy merely hasn't been imported yet, and that mock leaks to
# every test module that imports spacy afterwards (test_graph_extractor.py finds zero
# entities against a MagicMock).
try:
    import spacy  # noqa: F401
except ImportError:
    sys.modules["spacy"] = MagicMock()

with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "test",
    "OPENAI_MODEL": "gpt-4o",
}):
    from knowa.indexing import pipeline


def _make_db_mock(rowcount=1):
    cur = MagicMock()
    cur.rowcount = rowcount
    conn = MagicMock()
    conn.cursor.return_value.__enter__ = lambda s: cur
    conn.cursor.return_value.__exit__ = MagicMock(return_value=False)

    @contextmanager
    def get_conn():
        yield conn

    return get_conn, cur


# ── clear_source ──────────────────────────────────────────────────────────────

def test_clear_source_calls_graph_backend():
    get_conn, cur = _make_db_mock()
    mock_backend = MagicMock()

    with patch.object(pipeline, "get_graph_backend", return_value=mock_backend), \
         patch("knowa.storage.db.get_conn", get_conn):
        pipeline.clear_source("src-123")

    mock_backend.clear_for_source.assert_called_once_with("src-123")


def test_clear_source_deletes_pages_and_sync_state():
    get_conn, cur = _make_db_mock()
    mock_backend = MagicMock()

    with patch.object(pipeline, "get_graph_backend", return_value=mock_backend), \
         patch("knowa.storage.db.get_conn", get_conn):
        pipeline.clear_source("src-abc")

    sqls = [str(c.args[0]) for c in cur.execute.call_args_list]
    assert any("pages" in s for s in sqls)
    assert any("sync_state" in s for s in sqls)


def test_clear_source_returns_deleted_count():
    get_conn, cur = _make_db_mock(rowcount=7)
    mock_backend = MagicMock()

    with patch.object(pipeline, "get_graph_backend", return_value=mock_backend), \
         patch("knowa.storage.db.get_conn", get_conn):
        result = pipeline.clear_source("src")

    assert result == 7


# ── clear_all_sources ─────────────────────────────────────────────────────────

def test_clear_all_calls_graph_backend_clear_all():
    get_conn, cur = _make_db_mock()
    mock_backend = MagicMock()

    with patch.object(pipeline, "get_graph_backend", return_value=mock_backend), \
         patch("knowa.storage.db.get_conn", get_conn):
        pipeline.clear_all_sources()

    mock_backend.clear_all.assert_called_once()


def test_clear_all_deletes_pages_and_sync_state():
    get_conn, cur = _make_db_mock()
    mock_backend = MagicMock()

    with patch.object(pipeline, "get_graph_backend", return_value=mock_backend), \
         patch("knowa.storage.db.get_conn", get_conn):
        pipeline.clear_all_sources()

    sqls = [str(c.args[0]) for c in cur.execute.call_args_list]
    assert any("pages" in s for s in sqls)
    assert any("sync_state" in s for s in sqls)


def test_clear_all_returns_deleted_count():
    get_conn, cur = _make_db_mock(rowcount=42)
    mock_backend = MagicMock()

    with patch.object(pipeline, "get_graph_backend", return_value=mock_backend), \
         patch("knowa.storage.db.get_conn", get_conn):
        result = pipeline.clear_all_sources()

    assert result == 42


# ── graph_backend factory ─────────────────────────────────────────────────────

def test_get_graph_backend_returns_postgres_by_default():
    from knowa.storage.graph_backend import get_graph_backend
    from knowa.storage.postgres_graph import PostgresGraphBackend

    import knowa.storage.graph_backend as gb
    gb._backend = None  # reset singleton

    with patch.dict(os.environ, {"GRAPH_BACKEND": "postgres"}):
        backend = get_graph_backend()

    assert isinstance(backend, PostgresGraphBackend)
    gb._backend = None  # clean up


def test_get_graph_backend_singleton():
    from knowa.storage.graph_backend import get_graph_backend
    import knowa.storage.graph_backend as gb
    gb._backend = None

    b1 = get_graph_backend()
    b2 = get_graph_backend()
    assert b1 is b2
    gb._backend = None


# ── embedder compatibility guard ──────────────────────────────────────────────

from knowa.storage.index_metadata import EmbedderSpec, EmbeddingMismatchError  # noqa: E402

_STORED = EmbedderSpec("OpenAIEmbedder", "text-embedding-3-small", 1536)
_RUNTIME = EmbedderSpec("OpenAIEmbedder", "text-embedding-3-small", 512)


def _fake_embedder(dims: int = 512):
    emb = MagicMock()
    emb.model_name = "text-embedding-3-small"
    emb.dimensions = dims
    return emb


def _source():
    src = MagicMock()
    src.source_id = "src-1"
    src.source_type = "local"
    return src


def test_incremental_sync_blocked_before_any_write_on_mismatch():
    source = _source()
    with patch.object(pipeline, "prepare_incremental_index",
                      side_effect=EmbeddingMismatchError(_STORED, _RUNTIME)), \
         patch.object(pipeline, "get_last_synced", return_value=None), \
         patch.object(pipeline, "_index_page") as index_page, \
         patch.object(pipeline, "set_last_synced") as set_synced:
        try:
            pipeline.run_incremental_sync(source, embedder=_fake_embedder())
        except EmbeddingMismatchError:
            pass
        else:
            raise AssertionError("expected EmbeddingMismatchError")

    index_page.assert_not_called()
    source.fetch_all_pages.assert_not_called()
    set_synced.assert_not_called()


def test_single_page_index_blocked_on_mismatch():
    source = _source()
    with patch.object(pipeline, "prepare_incremental_index",
                      side_effect=EmbeddingMismatchError(_STORED, _RUNTIME)), \
         patch.object(pipeline, "_index_page") as index_page:
        try:
            pipeline.run_single_page(source, "page-1", embedder=_fake_embedder())
        except EmbeddingMismatchError:
            pass
        else:
            raise AssertionError("expected EmbeddingMismatchError")

    index_page.assert_not_called()


def test_full_rebuild_resets_vectors_then_records_metadata_on_completion():
    source = _source()
    source.fetch_all_pages.return_value = []
    events: list[str] = []
    get_conn, _ = _make_db_mock()

    with patch.object(pipeline, "prepare_incremental_index",
                      side_effect=EmbeddingMismatchError(_STORED, _RUNTIME)), \
         patch.object(pipeline, "prepare_full_rebuild",
                      side_effect=lambda spec: events.append(f"prepare:{spec.dimensions}")), \
         patch.object(pipeline, "record_active_embedder",
                      side_effect=lambda spec: events.append(f"record:{spec.dimensions}")), \
         patch.object(pipeline, "get_last_synced", return_value=None), \
         patch.object(pipeline, "set_last_synced", side_effect=lambda *a, **k: events.append("synced")), \
         patch("knowa.storage.db.get_conn", get_conn):
        stats = pipeline.run_full_rebuild(source, embedder=_fake_embedder(512))

    assert events == ["prepare:512", "synced", "record:512"]
    assert stats["errors"] == 0
