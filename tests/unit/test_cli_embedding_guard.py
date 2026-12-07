"""CLI: an embedder mismatch prints a clean warning (no traceback) and only
re-embeds after the user agrees."""
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

try:
    import spacy  # noqa: F401
except ImportError:
    sys.modules["spacy"] = MagicMock()

# API_KEY matches test_auth.py — see the note in test_api_embedding_guard.py.
with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "correct-key",
    "OPENAI_MODEL": "gpt-4o",
}):
    import cli
    from knowa.storage.index_metadata import EmbedderSpec, EmbeddingMismatchError

_MISMATCH = EmbeddingMismatchError(
    EmbedderSpec("OpenAIEmbedder", "text-embedding-3-small", 1536),
    EmbedderSpec("OpenAIEmbedder", "text-embedding-3-small", 512),
)
_STATS = {"indexed": 1, "deleted": 0, "errors": 0, "full_rebuild": True}


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "a.md").write_text("# hello")
    return str(tmp_path)


@pytest.fixture
def db(monkeypatch):
    """Stub the DB boundary; tests set check_compatible's behaviour."""
    m = MagicMock()
    monkeypatch.setattr("knowa.storage.db.run_migrations", m.run_migrations)
    monkeypatch.setattr("knowa.storage.index_metadata.check_compatible", m.check_compatible)
    monkeypatch.setattr("knowa.storage.sync_store.list_sources",
                        lambda: [{"source_id": "/other", "label": "wiki"}])
    monkeypatch.setattr("knowa.storage.sync_store.get_last_synced", lambda _sid: None)
    monkeypatch.setattr("knowa.storage.chunk_store.get_token_stats", lambda *_a, **_k: {})
    monkeypatch.setattr("knowa.indexing.pipeline.run_full_rebuild", m.run_full_rebuild)
    monkeypatch.setattr("knowa.indexing.pipeline.run_incremental_sync", m.run_incremental_sync)
    m.run_full_rebuild.return_value = _STATS
    m.run_incremental_sync.return_value = _STATS
    return m


def _interactive(monkeypatch, answer: str):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _prompt="": answer)


def _run(argv):
    args = cli.build_parser().parse_args(argv)
    return args.func(args)


def test_index_mismatch_non_interactive_aborts_with_clean_warning(db, docs, monkeypatch, capsys):
    db.check_compatible.side_effect = _MISMATCH
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)

    assert _run(["index", docs]) == 1

    err = capsys.readouterr().err
    assert "Embedding configuration mismatch" in err
    assert "--yes" in err
    assert "Traceback" not in err
    db.run_incremental_sync.assert_not_called()
    db.run_full_rebuild.assert_not_called()


def test_index_mismatch_user_accepts_runs_full_rebuild(db, docs, monkeypatch, capsys):
    db.check_compatible.side_effect = _MISMATCH
    _interactive(monkeypatch, "y")

    assert _run(["index", docs]) == 0

    db.run_full_rebuild.assert_called_once()
    db.run_incremental_sync.assert_not_called()
    assert "wiki" in capsys.readouterr().err  # other affected sources are listed


def test_index_full_mismatch_user_declines_does_nothing(db, docs, monkeypatch):
    db.check_compatible.side_effect = _MISMATCH
    _interactive(monkeypatch, "n")

    assert _run(["index", docs, "--full"]) == 1

    db.run_full_rebuild.assert_not_called()


def test_index_mismatch_yes_flag_skips_prompt(db, docs, monkeypatch):
    db.check_compatible.side_effect = _MISMATCH
    monkeypatch.setattr("builtins.input", lambda _p="": pytest.fail("must not prompt"))

    assert _run(["index", docs, "--yes"]) == 0

    db.run_full_rebuild.assert_called_once()


def test_index_without_mismatch_does_not_prompt(db, docs, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _p="": pytest.fail("must not prompt"))

    assert _run(["index", docs]) == 0

    db.run_incremental_sync.assert_called_once()


def test_chat_mismatch_prints_clean_warning(db, capsys):
    db.check_compatible.side_effect = _MISMATCH

    assert _run(["chat", "what is the refund policy?"]) == 1

    err = capsys.readouterr().err
    assert "Embedding configuration mismatch" in err
    assert "Traceback" not in err
