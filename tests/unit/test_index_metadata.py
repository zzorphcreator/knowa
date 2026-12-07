"""Unit tests for embedder/index compatibility — no DB or OpenAI calls."""
import os
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "test",
    "OPENAI_MODEL": "gpt-4o",
}):
    from knowa.storage.index_metadata import (
        EmbedderSpec,
        EmbeddingMismatchError,
        assert_compatible,
        embedder_spec,
    )
    from knowa.config import settings
    from knowa.embedders.openai import OpenAIEmbedder

SMALL = EmbedderSpec("OpenAIEmbedder", "text-embedding-3-small", 1536)


# ── compatibility rule ───────────────────────────────────────────────────────

def test_dimension_mismatch_raises_with_db_and_runtime_details():
    runtime = EmbedderSpec("OpenAIEmbedder", "text-embedding-3-small", 512)

    with pytest.raises(EmbeddingMismatchError) as exc_info:
        assert_compatible(SMALL, runtime)

    msg = str(exc_info.value)
    assert "text-embedding-3-small" in msg
    assert "1536" in msg and "512" in msg
    assert exc_info.value.stored == SMALL
    assert exc_info.value.runtime == runtime


def test_same_dimension_different_model_raises():
    runtime = EmbedderSpec("OpenAIEmbedder", "text-embedding-3-large", 1536)
    with pytest.raises(EmbeddingMismatchError) as exc_info:
        assert_compatible(SMALL, runtime)
    assert "text-embedding-3-large" in str(exc_info.value)


def test_error_message_gives_both_recovery_options():
    runtime = EmbedderSpec("OpenAIEmbedder", "text-embedding-3-small", 512)
    with pytest.raises(EmbeddingMismatchError) as exc_info:
        assert_compatible(SMALL, runtime)
    msg = str(exc_info.value)
    assert "EMBEDDING_DIMENSIONS" in msg
    assert "knowa index <path> --full" in msg
    assert "/admin/rebuild?full=true" in msg


def test_matching_spec_passes():
    assert_compatible(SMALL, EmbedderSpec("OpenAIEmbedder", "text-embedding-3-small", 1536))


def test_empty_index_accepts_any_embedder():
    assert_compatible(None, EmbedderSpec("Custom", "anything", 7))


def test_legacy_index_compares_dimensions_only():
    legacy = EmbedderSpec("unknown", None, 1536)
    assert_compatible(legacy, EmbedderSpec("OpenAIEmbedder", "text-embedding-3-large", 1536))
    with pytest.raises(EmbeddingMismatchError) as exc_info:
        assert_compatible(legacy, EmbedderSpec("OpenAIEmbedder", "text-embedding-3-small", 512))
    assert "legacy" in str(exc_info.value)


def test_embedder_class_alone_does_not_count_as_mismatch():
    assert_compatible(SMALL, EmbedderSpec("MyWrapper", "text-embedding-3-small", 1536))


# ── embedder identity ────────────────────────────────────────────────────────

def test_default_spec_comes_from_env_settings():
    spec = embedder_spec()
    assert spec == EmbedderSpec(
        "OpenAIEmbedder", settings.openai_embedding_model, settings.embedding_dimensions
    )


def test_openai_embedder_spec_reflects_its_model_and_dimensions():
    spec = embedder_spec(OpenAIEmbedder(api_key="k", model="text-embedding-3-large", dimensions=3072))
    assert spec == EmbedderSpec("OpenAIEmbedder", "text-embedding-3-large", 3072)


def test_default_embedder_and_default_spec_agree():
    """Index (OpenAIEmbedder()) and query (settings-based embed_query) must look identical."""
    assert embedder_spec(OpenAIEmbedder(api_key="k")) == embedder_spec()


def test_custom_embedder_without_model_name_falls_back_to_class_name():
    class MyEmbedder:
        dimensions = 8

        def embed(self, texts):
            return [[0.0] * 8 for _ in texts]

    assert embedder_spec(MyEmbedder()) == EmbedderSpec("MyEmbedder", "MyEmbedder", 8)


def test_import_knowa_needs_no_env_vars(tmp_path):
    """KnowledgeBase(database_url=...) sets DATABASE_URL before settings load, so
    `import knowa` (which exports EmbeddingMismatchError) must not build Settings."""
    import subprocess
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": repo}
    result = subprocess.run(
        [sys.executable, "-c", "import knowa; knowa.EmbeddingMismatchError"],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
