"""Unit tests for storage layer — all DB calls are mocked."""
import os
import sys
import pytest
from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch, call

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "test",
    "OPENAI_MODEL": "gpt-4o",
}):
    from knowa.indexing.chunker import Chunk
    from knowa.connectors.base import WikiPage
    from knowa.storage import chunk_store, page_store, sync_store


# ── shared DB mock ────────────────────────────────────────────────────────────

def _make_mock(rows=None, description=None, rowcount=0):
    """Return (get_conn_fn, cursor_mock)."""
    cur = MagicMock()
    cur.fetchall.return_value = rows or []
    cur.fetchone.return_value = rows[0] if rows else None
    cur.description = description or []
    cur.rowcount = rowcount

    conn = MagicMock()
    conn.cursor.return_value.__enter__ = lambda s: cur
    conn.cursor.return_value.__exit__ = MagicMock(return_value=False)

    @contextmanager
    def get_conn():
        yield conn

    return get_conn, cur


def _page(id="p1", source_id="src", source_type="local", title="Title", content="content"):
    return WikiPage(
        id=id, source_id=source_id, source_type=source_type,
        title=title, content=content, url=None, last_edited_at=None,
    )


def _chunk(id="c1", page_id="p1", chunk_type="child"):
    return Chunk(
        id=id, page_id=page_id, parent_id=None,
        chunk_type=chunk_type, content="text", token_count=10,
        chunk_index=0, metadata={},
    )


# ── chunk_store ───────────────────────────────────────────────────────────────

def test_upsert_chunks_calls_execute_per_chunk():
    get_conn, cur = _make_mock()
    chunks = [_chunk("c1"), _chunk("c2")]
    embeddings = [[0.1] * 3, [0.2] * 3]
    with patch.object(chunk_store, "get_conn", get_conn):
        chunk_store.upsert_chunks(chunks, embeddings)
    assert cur.execute.call_count == 2


def test_upsert_chunks_passes_none_embedding_through_as_null():
    """Parent chunks carry no vector. A zero vector would land in the ivfflat
    index alongside the children and starve every probe — see 004_vector_index.sql."""
    get_conn, cur = _make_mock()
    chunks = [_chunk("p1", chunk_type="parent"), _chunk("c1")]
    embeddings = [None, [0.2] * 3]
    with patch.object(chunk_store, "get_conn", get_conn):
        chunk_store.upsert_chunks(chunks, embeddings)
    parent_params = cur.execute.call_args_list[0][0][1]
    child_params = cur.execute.call_args_list[1][0][1]
    assert parent_params[6] is None
    assert child_params[6] == "[0.2, 0.2, 0.2]"


def test_upsert_chunks_empty_list_makes_no_db_calls():
    get_conn, cur = _make_mock()
    with patch.object(chunk_store, "get_conn", get_conn):
        chunk_store.upsert_chunks([], [])
    cur.execute.assert_not_called()


def test_delete_chunks_for_page_executes():
    get_conn, cur = _make_mock()
    with patch.object(chunk_store, "get_conn", get_conn):
        chunk_store.delete_chunks_for_page("page-1")
    cur.execute.assert_called_once()
    assert "page-1" in str(cur.execute.call_args)


def test_get_parent_chunk_returns_none_when_missing():
    get_conn, cur = _make_mock(rows=None)
    cur.fetchone.return_value = None
    cur.description = [("id",), ("page_id",), ("content",), ("token_count",)]
    with patch.object(chunk_store, "get_conn", get_conn):
        result = chunk_store.get_parent_chunk("nonexistent")
    assert result is None


def test_get_parent_chunk_returns_dict_when_found():
    row = ("c1", "p1", "text content", 42)
    get_conn, cur = _make_mock(rows=[row])
    cur.description = [("id",), ("page_id",), ("content",), ("token_count",)]
    with patch.object(chunk_store, "get_conn", get_conn):
        result = chunk_store.get_parent_chunk("c1")
    assert result["id"] == "c1"
    assert result["token_count"] == 42


def test_get_parent_chunks_batch_returns_empty_for_empty_input():
    get_conn, cur = _make_mock()
    with patch.object(chunk_store, "get_conn", get_conn):
        result = chunk_store.get_parent_chunks_batch([])
    assert result == {}
    cur.execute.assert_not_called()


def test_search_chunks_scoped_uses_source_id():
    get_conn, cur = _make_mock()
    cur.description = [("id",), ("page_id",), ("parent_id",), ("content",), ("token_count",), ("score",)]
    with patch.object(chunk_store, "get_conn", get_conn):
        chunk_store.search_chunks([0.1] * 3, top_k=5, source_id="my-source")
    sql_arg = cur.execute.call_args[0][0]
    assert "source_id" in sql_arg or "JOIN" in sql_arg


def test_search_chunks_unscoped_no_join():
    get_conn, cur = _make_mock()
    cur.description = [("id",), ("page_id",), ("parent_id",), ("content",), ("token_count",), ("score",)]
    with patch.object(chunk_store, "get_conn", get_conn):
        chunk_store.search_chunks([0.1] * 3, top_k=5, source_id=None)
    sql_arg = cur.execute.call_args[0][0]
    assert "JOIN" not in sql_arg


# ── page_store ────────────────────────────────────────────────────────────────

def test_upsert_page_calls_execute():
    get_conn, cur = _make_mock()
    with patch.object(page_store, "get_conn", get_conn):
        page_store.upsert_page(_page())
    cur.execute.assert_called_once()


def test_delete_page_calls_execute():
    get_conn, cur = _make_mock()
    with patch.object(page_store, "get_conn", get_conn):
        page_store.delete_page("p1")
    cur.execute.assert_called_once()
    assert "p1" in str(cur.execute.call_args)


def test_get_page_by_id_returns_none_when_missing():
    get_conn, cur = _make_mock(rows=None)
    cur.fetchone.return_value = None
    cur.description = [("id",), ("title",), ("url",), ("content",), ("source_type",), ("metadata",)]
    with patch.object(page_store, "get_conn", get_conn):
        result = page_store.get_page_by_id("missing")
    assert result is None


def test_get_page_by_id_returns_dict_when_found():
    row = ("p1", "My Title", None, "content", "local", "{}")
    get_conn, cur = _make_mock(rows=[row])
    cur.description = [("id",), ("title",), ("url",), ("content",), ("source_type",), ("metadata",)]
    with patch.object(page_store, "get_conn", get_conn):
        result = page_store.get_page_by_id("p1")
    assert result["title"] == "My Title"


def test_get_page_ids_by_source_returns_list():
    get_conn, cur = _make_mock(rows=[("id1",), ("id2",)])
    with patch.object(page_store, "get_conn", get_conn):
        result = page_store.get_page_ids_by_source("src")
    assert result == ["id1", "id2"]


def test_get_pages_by_ids_returns_empty_for_empty_input():
    get_conn, cur = _make_mock()
    with patch.object(page_store, "get_conn", get_conn):
        result = page_store.get_pages_by_ids([])
    assert result == {}
    cur.execute.assert_not_called()


def test_search_pages_scoped_passes_source_id():
    get_conn, cur = _make_mock()
    cur.description = [("id",), ("title",), ("url",), ("source_type",), ("rank",)]
    with patch.object(page_store, "get_conn", get_conn):
        page_store.search_pages("query", limit=3, source_id="my-src")
    sql_arg = cur.execute.call_args[0][0]
    assert "source_id" in sql_arg


# ── sync_store ────────────────────────────────────────────────────────────────

def test_get_last_synced_returns_none_when_missing():
    get_conn, cur = _make_mock(rows=None)
    cur.fetchone.return_value = None
    with patch.object(sync_store, "get_conn", get_conn):
        result = sync_store.get_last_synced("src")
    assert result is None


def test_get_last_synced_returns_datetime():
    now = datetime.now(timezone.utc)
    get_conn, cur = _make_mock(rows=[(now,)])
    with patch.object(sync_store, "get_conn", get_conn):
        result = sync_store.get_last_synced("src")
    assert result == now


def test_set_last_synced_calls_execute():
    get_conn, cur = _make_mock()
    now = datetime.now(timezone.utc)
    with patch.object(sync_store, "get_conn", get_conn):
        sync_store.set_last_synced("src", "local", now, label="My Docs")
    cur.execute.assert_called_once()


def test_resolve_source_id_by_label_first():
    get_conn, cur = _make_mock()
    cur.fetchone.side_effect = [("actual-source-id",), None]
    with patch.object(sync_store, "get_conn", get_conn):
        result = sync_store.resolve_source_id("My Docs")
    assert result == "actual-source-id"


def test_resolve_source_id_falls_back_to_raw_id():
    get_conn, cur = _make_mock()
    # First call (label lookup) returns None, second call (raw id) returns a match
    cur.fetchone.side_effect = [None, ("raw-source-id",)]
    with patch.object(sync_store, "get_conn", get_conn):
        result = sync_store.resolve_source_id("raw-source-id")
    assert result == "raw-source-id"


def test_resolve_source_id_returns_none_when_not_found():
    get_conn, cur = _make_mock()
    cur.fetchone.side_effect = [None, None]
    with patch.object(sync_store, "get_conn", get_conn):
        result = sync_store.resolve_source_id("unknown")
    assert result is None
