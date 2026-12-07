"""API surfaces an embedder mismatch as HTTP 409 with recovery steps, never a 500."""
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

try:
    import spacy  # noqa: F401
except ImportError:
    sys.modules["spacy"] = MagicMock()

# API_KEY matches test_auth.py: whichever module imports knowa.config first fixes
# the settings singleton, and this file sorts before test_auth.py.
with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "correct-key",
    "OPENAI_MODEL": "gpt-4o",
}):
    from fastapi.testclient import TestClient
    from knowa.api import main
    from knowa.api.routes import admin, query
    from knowa.storage.index_metadata import EmbedderSpec, EmbeddingMismatchError

# No `with` block: startup (run_migrations) must not touch a real DB.
_client = TestClient(main.app, raise_server_exceptions=False)
_HEADERS = {"X-API-Key": "test"}
_MISMATCH = EmbeddingMismatchError(
    EmbedderSpec("OpenAIEmbedder", "text-embedding-3-small", 1536),
    EmbedderSpec("OpenAIEmbedder", "text-embedding-3-large", 3072),
)


def _auth():
    return patch("knowa.api.middleware.auth.settings.api_key", "test")


# ── /query ────────────────────────────────────────────────────────────────────

def test_query_mismatch_returns_409_with_recovery_instructions():
    with _auth(), patch.object(query, "hybrid_query", side_effect=_MISMATCH):
        res = _client.post("/query", json={"question": "refund?"}, headers=_HEADERS)

    assert res.status_code == 409
    detail = res.json()["detail"]
    assert "text-embedding-3-small" in detail and "3072" in detail
    assert "/admin/rebuild?full=true" in detail


def test_query_stream_mismatch_returns_409_before_streaming():
    with _auth(), patch.object(query, "check_compatible", side_effect=_MISMATCH), \
         patch.object(query, "hybrid_stream_query") as stream:
        res = _client.post("/query/stream", json={"question": "refund?"}, headers=_HEADERS)

    assert res.status_code == 409
    stream.assert_not_called()


# ── admin indexing endpoints ─────────────────────────────────────────────────

def test_incremental_rebuild_mismatch_returns_409_and_schedules_nothing():
    with _auth(), patch.object(admin, "check_compatible", side_effect=_MISMATCH), \
         patch.object(admin, "_run_rebuild") as run:
        res = _client.post("/admin/rebuild", headers=_HEADERS)

    assert res.status_code == 409
    run.assert_not_called()


def test_full_rebuild_mismatch_requires_confirm():
    with _auth(), patch.object(admin, "check_compatible", side_effect=_MISMATCH), \
         patch.object(admin, "_run_rebuild") as run:
        res = _client.post("/admin/rebuild?full=true", headers=_HEADERS)

    assert res.status_code == 409
    assert "confirm=true" in res.json()["detail"]
    run.assert_not_called()


def test_full_rebuild_mismatch_with_confirm_proceeds():
    with _auth(), patch.object(admin, "check_compatible", side_effect=_MISMATCH), \
         patch.object(admin, "_run_rebuild") as run:
        res = _client.post("/admin/rebuild?full=true&confirm=true", headers=_HEADERS)

    assert res.status_code == 200
    run.assert_called_once()


def test_full_rebuild_without_mismatch_needs_no_confirm():
    with _auth(), patch.object(admin, "check_compatible"), \
         patch.object(admin, "_run_rebuild") as run:
        res = _client.post("/admin/rebuild?full=true", headers=_HEADERS)

    assert res.status_code == 200
    run.assert_called_once()


def test_index_local_dir_mismatch_returns_409(tmp_path):
    with _auth(), patch.object(admin, "check_compatible", side_effect=_MISMATCH), \
         patch.object(admin, "run_incremental_sync") as sync:
        res = _client.post("/admin/index-local-dir", json={"directory": str(tmp_path)}, headers=_HEADERS)

    assert res.status_code == 409
    sync.assert_not_called()


def test_index_page_mismatch_returns_409():
    with _auth(), patch.object(admin, "check_compatible", side_effect=_MISMATCH), \
         patch.object(admin, "run_single_page") as single:
        res = _client.post("/admin/index-page?page_id=abc", headers=_HEADERS)

    assert res.status_code == 409
    single.assert_not_called()


def test_startup_logs_mismatch_so_bad_deploys_surface_immediately(caplog):
    with patch.object(main, "run_migrations"), \
         patch.object(main, "check_compatible", side_effect=_MISMATCH), \
         TestClient(main.app):  # `with` runs startup
        pass

    assert "Embedding configuration mismatch" in caplog.text
