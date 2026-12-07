"""Unit tests for embedder-configuration validation — all DB calls are mocked."""
import asyncio
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "test",
    "OPENAI_MODEL": "gpt-4o",
    "OPENAI_EMBEDDING_MODEL": "text-embedding-3-small",
    "EMBEDDING_DIMENSIONS": "1536",
}):
    from knowa.config import settings
    from knowa.connectors.base import WikiPage
    from knowa.embedders.openai import OpenAIEmbedder
    from knowa.exceptions import EmbeddingMismatchError
    from knowa.storage import index_metadata
    from knowa.storage.index_metadata import IndexMetadata


RUNTIME_MODEL = settings.openai_embedding_model
RUNTIME_DIMS = int(settings.embedding_dimensions)


class FakeEmbedder:
    """Minimal Embedder-protocol implementation for tests."""

    def __init__(self, dimensions=8, model_name=None):
        self.dimensions = dimensions
        if model_name is not None:
            self.model_name = model_name

    def embed(self, texts):
        return [[0.1] * self.dimensions for _ in texts]


def _mismatch(**overrides):
    kwargs = {
        "db_model": "text-embedding-3-small",
        "db_dimensions": 1536,
        "db_embedder": "OpenAIEmbedder",
        "runtime_model": "text-embedding-3-small",
        "runtime_dimensions": 512,
        "runtime_embedder": "OpenAIEmbedder",
    }
    kwargs.update(overrides)
    return EmbeddingMismatchError(**kwargs)


def _stored_row(model=RUNTIME_MODEL, dims=RUNTIME_DIMS, cls="OpenAIEmbedder"):
    return IndexMetadata(
        id=1, embedder_class=cls, model_name=model, dimensions=dims,
        is_active=True, created_at=datetime.now(timezone.utc),
    )


def _make_conn(fetchone_values):
    """Mock get_conn whose cursor yields fetchone_values in order."""
    cur = MagicMock()
    cur.fetchone.side_effect = list(fetchone_values)
    conn = MagicMock()
    conn.cursor.return_value.__enter__ = lambda s: cur
    conn.cursor.return_value.__exit__ = MagicMock(return_value=False)

    @contextmanager
    def get_conn():
        yield conn

    return get_conn, cur


def _page(id="p1"):
    return WikiPage(
        id=id, title="Title", content="Some content for tests.",
        url=None, last_edited_at=None, source_type="test", source_id="stub",
    )


# ── runtime_embedder_info ─────────────────────────────────────────────────────

def test_runtime_info_defaults_from_settings():
    assert index_metadata.runtime_embedder_info(None) == (
        "OpenAIEmbedder", RUNTIME_MODEL, RUNTIME_DIMS,
    )


def test_runtime_info_openai_embedder():
    embedder = OpenAIEmbedder(api_key="sk-test", model="m-1", dimensions=7)
    assert index_metadata.runtime_embedder_info(embedder) == ("OpenAIEmbedder", "m-1", 7)


def test_openai_embedder_exposes_model_name():
    embedder = OpenAIEmbedder(api_key="sk-test", model="m-1", dimensions=7)
    assert embedder.model_name == "m-1"


def test_runtime_info_custom_embedder_with_model_name():
    embedder = FakeEmbedder(dimensions=8, model_name="fake-model")
    assert index_metadata.runtime_embedder_info(embedder) == (
        "FakeEmbedder", "fake-model", 8,
    )


def test_runtime_info_custom_embedder_without_model_is_unknown():
    embedder = FakeEmbedder(dimensions=8)
    assert index_metadata.runtime_embedder_info(embedder) == (
        "FakeEmbedder", "unknown", 8,
    )


def test_runtime_info_falls_back_to_legacy_model_attr():
    embedder = FakeEmbedder(dimensions=8)
    embedder._model = "legacy-model"
    assert index_metadata.runtime_embedder_info(embedder)[1] == "legacy-model"


# ── EmbeddingMismatchError message ────────────────────────────────────────────

def test_error_shows_db_vs_runtime_and_recovery_options():
    err = _mismatch()
    msg = str(err)
    assert err.differing == ("dimensions",)
    assert "1536" in msg and "512" in msg
    assert "EMBEDDING_DIMENSIONS" in msg
    assert "knowa index" in msg and "--full" in msg
    assert "full=true" in msg
    assert "full=True" in msg


def test_error_same_dim_model_mismatch_names_both_models():
    err = _mismatch(db_model="model-a", runtime_model="model-b",
                    db_dimensions=1536, runtime_dimensions=1536)
    assert err.differing == ("model",)
    assert "model-a" in str(err) and "model-b" in str(err)


def test_error_legacy_mentions_vector_fallback():
    err = _mismatch(db_model="unknown", db_dimensions=512, db_embedder="unknown",
                    legacy=True)
    msg = str(err).lower()
    assert "legacy" in msg
    assert "vector(512)" in str(err)


# ── validate_embedding_compat ─────────────────────────────────────────────────

def test_validate_empty_index_allows_anything():
    with patch.object(index_metadata, "chunks_exist", return_value=False), \
         patch.object(index_metadata, "get_active_metadata") as get_active:
        assert index_metadata.validate_embedding_compat(None) is None
        get_active.assert_not_called()


def test_validate_empty_index_ignores_stale_metadata():
    """A cleared index may be rebuilt with a new config without --full."""
    with patch.object(index_metadata, "chunks_exist", return_value=False), \
         patch.object(index_metadata, "get_active_metadata",
                      return_value=_stored_row(model="old-model", dims=64)):
        assert index_metadata.validate_embedding_compat(None) is None


def test_validate_matching_metadata_allows():
    stored = _stored_row()
    with patch.object(index_metadata, "chunks_exist", return_value=True), \
         patch.object(index_metadata, "get_active_metadata", return_value=stored):
        assert index_metadata.validate_embedding_compat(None) is stored


def test_validate_dimension_mismatch_raises():
    stored = _stored_row(dims=RUNTIME_DIMS + 7)
    with patch.object(index_metadata, "chunks_exist", return_value=True), \
         patch.object(index_metadata, "get_active_metadata", return_value=stored):
        try:
            index_metadata.validate_embedding_compat(None)
        except EmbeddingMismatchError as exc:
            assert exc.db_dimensions == RUNTIME_DIMS + 7
            assert exc.runtime_dimensions == RUNTIME_DIMS
            assert exc.legacy is False
        else:
            raise AssertionError("expected EmbeddingMismatchError")


def test_validate_model_mismatch_same_dim_raises():
    stored = _stored_row(model="other-model")
    with patch.object(index_metadata, "chunks_exist", return_value=True), \
         patch.object(index_metadata, "get_active_metadata", return_value=stored):
        try:
            index_metadata.validate_embedding_compat(None)
        except EmbeddingMismatchError as exc:
            assert exc.differing == ("model",)
        else:
            raise AssertionError("expected EmbeddingMismatchError")


def test_validate_legacy_dim_mismatch_raises():
    legacy_dim = RUNTIME_DIMS + 7
    with patch.object(index_metadata, "chunks_exist", return_value=True), \
         patch.object(index_metadata, "get_active_metadata", return_value=None), \
         patch.object(index_metadata, "detect_column_dimension", return_value=legacy_dim):
        try:
            index_metadata.validate_embedding_compat(None)
        except EmbeddingMismatchError as exc:
            assert exc.legacy is True
            assert exc.db_model == "unknown"
            assert exc.db_dimensions == legacy_dim
        else:
            raise AssertionError("expected EmbeddingMismatchError")


def test_validate_legacy_dim_match_skips_model_check():
    """Legacy indexes have no recorded model — matching dims must pass."""
    with patch.object(index_metadata, "chunks_exist", return_value=True), \
         patch.object(index_metadata, "get_active_metadata", return_value=None), \
         patch.object(index_metadata, "detect_column_dimension", return_value=RUNTIME_DIMS):
        result = index_metadata.validate_embedding_compat(None)
        assert result is not None and result.legacy is True


def test_validate_legacy_unknown_column_warns_and_allows():
    with patch.object(index_metadata, "chunks_exist", return_value=True), \
         patch.object(index_metadata, "get_active_metadata", return_value=None), \
         patch.object(index_metadata, "detect_column_dimension", return_value=None):
        assert index_metadata.validate_embedding_compat(None) is None


# ── record_active_metadata ────────────────────────────────────────────────────

def test_record_first_run_inserts_active_row():
    created = datetime.now(timezone.utc)
    get_conn, cur = _make_conn([None, (7, created)])
    with patch.object(index_metadata, "get_conn", get_conn):
        row = index_metadata.record_active_metadata("OpenAIEmbedder", "m", 1536)
    sqls = [str(c.args[0]) for c in cur.execute.call_args_list]
    assert any("UPDATE index_metadata SET is_active = FALSE" in s for s in sqls)
    assert any("INSERT INTO index_metadata" in s for s in sqls)
    assert row.id == 7 and row.is_active is True
    assert (row.embedder_class, row.model_name, row.dimensions) == ("OpenAIEmbedder", "m", 1536)


def test_record_identical_config_is_noop():
    stored = _stored_row()
    get_conn, cur = _make_conn([(
        stored.id, stored.embedder_class, stored.model_name,
        stored.dimensions, stored.is_active, stored.created_at,
    )])
    with patch.object(index_metadata, "get_conn", get_conn):
        row = index_metadata.record_active_metadata(
            stored.embedder_class, stored.model_name, stored.dimensions)
    assert row == stored
    assert cur.execute.call_count == 1  # SELECT only — no UPDATE/INSERT


def test_record_change_deactivates_old_and_keeps_history():
    created = datetime.now(timezone.utc)
    get_conn, cur = _make_conn([
        (3, "OpenAIEmbedder", "old-model", 1536, True, created),
        (4, created),
    ])
    with patch.object(index_metadata, "get_conn", get_conn):
        row = index_metadata.record_active_metadata("OpenAIEmbedder", "new-model", 512)
    sqls = [str(c.args[0]) for c in cur.execute.call_args_list]
    assert any("UPDATE index_metadata SET is_active = FALSE" in s for s in sqls)
    insert_call = [c for c in cur.execute.call_args_list if "INSERT INTO index_metadata" in str(c.args[0])][0]
    assert insert_call[0][1] == ("OpenAIEmbedder", "new-model", 512)
    assert row.id == 4 and row.is_active is True


# ── align_empty_index_column ──────────────────────────────────────────────────

def test_align_empty_index_resizes_column():
    with patch.object(index_metadata, "chunks_exist", return_value=False), \
         patch.object(index_metadata, "detect_column_dimension", return_value=1536), \
         patch.object(index_metadata, "adjust_embedding_column", return_value=True) as adjust:
        assert index_metadata.align_empty_index_column(512) is True
        adjust.assert_called_once_with(512)


def test_align_nonempty_index_never_alters():
    with patch.object(index_metadata, "chunks_exist", return_value=True), \
         patch.object(index_metadata, "adjust_embedding_column") as adjust:
        assert index_metadata.align_empty_index_column(512) is False
        adjust.assert_not_called()


def test_align_matching_dim_is_noop():
    with patch.object(index_metadata, "chunks_exist", return_value=False), \
         patch.object(index_metadata, "detect_column_dimension", return_value=512), \
         patch.object(index_metadata, "adjust_embedding_column") as adjust:
        assert index_metadata.align_empty_index_column(512) is False
        adjust.assert_not_called()


# ── pipeline enforcement ──────────────────────────────────────────────────────

def test_incremental_blocked_before_any_writes():
    from knowa.indexing import pipeline
    source = MagicMock()
    source.source_id = "stub"
    source.source_type = "test"
    with patch.object(pipeline, "validate_embedding_compat", side_effect=_mismatch()), \
         patch.object(pipeline, "get_last_synced") as last_synced:
        try:
            pipeline.run_incremental_sync(source, embedder=FakeEmbedder(8, "m"))
        except EmbeddingMismatchError:
            pass
        else:
            raise AssertionError("expected EmbeddingMismatchError")
    source.fetch_all_pages.assert_not_called()
    source.get_changed_since.assert_not_called()
    last_synced.assert_not_called()


def test_incremental_records_metadata_on_success():
    from knowa.indexing import pipeline
    source = MagicMock()
    source.source_id = "stub"
    source.source_type = "test"
    source.fetch_all_pages.return_value = [_page()]
    embedder = FakeEmbedder(8, "m")
    with patch.object(pipeline, "validate_embedding_compat", return_value=None), \
         patch.object(pipeline, "align_empty_index_column", return_value=False), \
         patch.object(pipeline, "get_last_synced", return_value=None), \
         patch.object(pipeline, "set_last_synced"), \
         patch.object(pipeline, "_index_page"), \
         patch.object(pipeline, "_llm_graph_pass"), \
         patch.object(pipeline, "record_runtime_metadata") as record:
        stats = pipeline.run_incremental_sync(source, embedder=embedder)
    assert stats["indexed"] == 1
    record.assert_called_once_with(embedder)


def test_full_rebuild_bypasses_validation_and_recovers():
    from knowa.indexing import pipeline
    source = MagicMock()
    source.source_id = "stub"
    source.source_type = "test"
    source.fetch_all_pages.return_value = [_page()]
    get_conn, _ = _make_conn([])
    embedder = FakeEmbedder(512, "new-model")
    with patch.object(pipeline, "validate_embedding_compat") as validate, \
         patch.object(pipeline, "adjust_embedding_column", return_value=True) as adjust, \
         patch.object(pipeline, "get_last_synced", return_value=None), \
         patch.object(pipeline, "set_last_synced"), \
         patch.object(pipeline, "_index_page"), \
         patch.object(pipeline, "_llm_graph_pass"), \
         patch.object(pipeline, "record_runtime_metadata") as record, \
         patch("knowa.storage.db.get_conn", get_conn):
        stats = pipeline.run_full_rebuild(source, embedder=embedder)
    validate.assert_not_called()
    adjust.assert_called_once_with(512)
    record.assert_called_once_with(embedder)
    assert stats["indexed"] == 1


def test_single_page_index_validates_before_writes():
    from knowa.indexing import pipeline
    source = MagicMock()
    with patch.object(pipeline, "validate_embedding_compat", side_effect=_mismatch()):
        try:
            pipeline.run_single_page(source, "page-1", embedder=FakeEmbedder(8, "m"))
        except EmbeddingMismatchError:
            pass
        else:
            raise AssertionError("expected EmbeddingMismatchError")
    source.fetch_page_recursive.assert_not_called()


# ── retrieval enforcement ─────────────────────────────────────────────────────

def test_retrieve_validates_before_search():
    import knowa.retrieval.hybrid as hybrid
    with patch.object(hybrid, "validate_embedding_compat", side_effect=_mismatch()), \
         patch.object(hybrid, "_run_vector_search") as vector:
        try:
            hybrid.retrieve("hello", embedder=FakeEmbedder(8, "m"))
        except EmbeddingMismatchError:
            pass
        else:
            raise AssertionError("expected EmbeddingMismatchError")
        vector.assert_not_called()


def test_query_validates_before_search():
    import knowa.retrieval.hybrid as hybrid
    with patch.object(hybrid, "validate_embedding_compat", side_effect=_mismatch()):
        try:
            hybrid.query("hello")
        except EmbeddingMismatchError:
            pass
        else:
            raise AssertionError("expected EmbeddingMismatchError")


def test_query_skips_validation_when_index_unused():
    import knowa.retrieval.hybrid as hybrid
    message = MagicMock()
    message.content = "Final answer"
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    client = MagicMock()
    client.chat.completions.create.return_value = response
    with patch.object(hybrid, "validate_embedding_compat") as validate, \
         patch.object(hybrid, "_get_client", return_value=client):
        result = hybrid.query("hello", use_index=False, raw_context="docs")
    validate.assert_not_called()
    assert result["answer"] == "Final answer"


def test_stream_query_validates_eagerly_on_call():
    import knowa.retrieval.hybrid as hybrid
    with patch.object(hybrid, "validate_embedding_compat", side_effect=_mismatch()):
        try:
            hybrid.stream_query("hello")
        except EmbeddingMismatchError:
            pass
        else:
            raise AssertionError("expected EmbeddingMismatchError")


def test_stream_query_skips_validation_when_index_unused():
    import knowa.retrieval.hybrid as hybrid
    with patch.object(hybrid, "validate_embedding_compat") as validate:
        gen = hybrid.stream_query("hello", use_index=False, raw_context="docs")
        validate.assert_not_called()
        gen.close()


# ── CLI ───────────────────────────────────────────────────────────────────────

def _index_args(**overrides):
    import argparse
    kwargs = {
        "directory": "/tmp/docs",
        "full": False,
        "name": None,
        "workers": 1,
        "verbose": True,
        "yes": False,
    }
    kwargs.update(overrides)
    return argparse.Namespace(**kwargs)


def _mock_cli_source():
    source = MagicMock()
    source.source_id = "/tmp/docs"
    return source


def test_cli_index_incremental_mismatch_is_clean(capsys):
    import cli
    with patch("knowa.connectors.local.LocalDirectoryConnector",
               return_value=_mock_cli_source()), \
         patch("knowa.storage.db.run_migrations"), \
         patch("knowa.storage.index_metadata.validate_embedding_compat",
               side_effect=_mismatch()), \
         patch("knowa.indexing.pipeline.run_incremental_sync") as sync:
        rc = cli.cmd_index(_index_args())
    assert rc == 1
    sync.assert_not_called()
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "Embedding configuration mismatch" in err
    assert "knowa index" in err and "--full" in err


def test_cli_index_full_prompts_and_aborts_on_no(capsys):
    import cli
    with patch("knowa.connectors.local.LocalDirectoryConnector",
               return_value=_mock_cli_source()), \
         patch("knowa.storage.db.run_migrations"), \
         patch("knowa.storage.index_metadata.validate_embedding_compat",
               side_effect=_mismatch()), \
         patch("knowa.indexing.pipeline.run_full_rebuild") as rebuild, \
         patch("builtins.input", return_value="n") as user_input:
        rc = cli.cmd_index(_index_args(full=True))
    assert rc == 1
    user_input.assert_called_once()
    rebuild.assert_not_called()
    out = capsys.readouterr().out
    assert "Aborted" in out


def test_cli_index_full_proceeds_on_yes():
    import cli
    stats = {"indexed": 0, "deleted": 0, "errors": 0, "full_rebuild": True}
    with patch("knowa.connectors.local.LocalDirectoryConnector",
               return_value=_mock_cli_source()), \
         patch("knowa.storage.db.run_migrations"), \
         patch("knowa.storage.index_metadata.validate_embedding_compat",
               side_effect=_mismatch()), \
         patch("knowa.indexing.pipeline.run_full_rebuild",
               return_value=stats) as rebuild, \
         patch("builtins.input", return_value="y"):
        rc = cli.cmd_index(_index_args(full=True))
    assert rc == 0
    rebuild.assert_called_once()


def test_cli_index_full_yes_skips_prompt():
    import cli
    stats = {"indexed": 0, "deleted": 0, "errors": 0, "full_rebuild": True}
    with patch("knowa.connectors.local.LocalDirectoryConnector",
               return_value=_mock_cli_source()), \
         patch("knowa.storage.db.run_migrations"), \
         patch("knowa.indexing.pipeline.run_full_rebuild",
               return_value=stats) as rebuild, \
         patch("builtins.input", side_effect=AssertionError("must not prompt")):
        rc = cli.cmd_index(_index_args(full=True, yes=True))
    assert rc == 0
    rebuild.assert_called_once()


def test_cli_index_full_without_mismatch_does_not_prompt():
    import cli
    stats = {"indexed": 0, "deleted": 0, "errors": 0, "full_rebuild": True}
    with patch("knowa.connectors.local.LocalDirectoryConnector",
               return_value=_mock_cli_source()), \
         patch("knowa.storage.db.run_migrations"), \
         patch("knowa.storage.index_metadata.validate_embedding_compat",
               return_value=None), \
         patch("knowa.indexing.pipeline.run_full_rebuild",
               return_value=stats) as rebuild, \
         patch("builtins.input", side_effect=AssertionError("must not prompt")):
        rc = cli.cmd_index(_index_args(full=True))
    assert rc == 0
    rebuild.assert_called_once()


# ── FastAPI ───────────────────────────────────────────────────────────────────

def test_api_query_returns_409_with_instructions():
    from fastapi import HTTPException
    from knowa.api.routes.query import QueryRequest, query_endpoint
    with patch("knowa.api.routes.query.hybrid_query", side_effect=_mismatch()):
        try:
            asyncio.run(query_endpoint(QueryRequest(question="hi"), "key"))
        except HTTPException as exc:
            assert exc.status_code == 409
            assert "EMBEDDING_DIMENSIONS" in exc.detail
            assert "full=true" in exc.detail
        else:
            raise AssertionError("expected HTTP 409")


def test_api_query_stream_prevalidates_409():
    from fastapi import HTTPException
    from knowa.api.routes.query import QueryRequest, query_stream_endpoint
    with patch("knowa.api.routes.query.validate_embedding_compat",
               side_effect=_mismatch()):
        try:
            asyncio.run(query_stream_endpoint(QueryRequest(question="hi"), "key"))
        except HTTPException as exc:
            assert exc.status_code == 409
        else:
            raise AssertionError("expected HTTP 409")


def test_api_rebuild_incremental_returns_409_on_mismatch():
    from fastapi import BackgroundTasks, HTTPException
    from knowa.api.routes.admin import trigger_rebuild
    with patch("knowa.api.routes.admin.validate_embedding_compat",
               side_effect=_mismatch()):
        try:
            asyncio.run(trigger_rebuild(BackgroundTasks(), full=False,
                                        source_type=None, source_id=None, _="key"))
        except HTTPException as exc:
            assert exc.status_code == 409
        else:
            raise AssertionError("expected HTTP 409")


def test_api_rebuild_full_bypasses_mismatch_check():
    from fastapi import BackgroundTasks
    from knowa.api.routes.admin import trigger_rebuild
    with patch("knowa.api.routes.admin.validate_embedding_compat") as validate:
        result = asyncio.run(trigger_rebuild(BackgroundTasks(), full=True,
                                             source_type=None, source_id=None, _="key"))
    validate.assert_not_called()
    assert result.status == "accepted"


def test_api_index_single_page_returns_409_on_mismatch():
    from fastapi import BackgroundTasks, HTTPException
    from knowa.api.routes.admin import index_single_page
    with patch("knowa.api.routes.admin.validate_embedding_compat",
               side_effect=_mismatch()):
        try:
            asyncio.run(index_single_page("page-1", BackgroundTasks(), "key"))
        except HTTPException as exc:
            assert exc.status_code == 409
        else:
            raise AssertionError("expected HTTP 409")


def test_api_index_local_dir_incremental_returns_409_on_mismatch():
    from fastapi import BackgroundTasks, HTTPException
    from knowa.api.routes.admin import IndexLocalDirRequest, index_local_dir
    with patch("knowa.api.routes.admin.LocalDirectoryConnector"), \
         patch("knowa.api.routes.admin.validate_embedding_compat",
               side_effect=_mismatch()):
        try:
            asyncio.run(index_local_dir(
                IndexLocalDirRequest(directory="/tmp/docs"),
                BackgroundTasks(), full=False, _="key"))
        except HTTPException as exc:
            assert exc.status_code == 409
        else:
            raise AssertionError("expected HTTP 409")
