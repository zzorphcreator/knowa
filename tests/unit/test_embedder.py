"""Unit tests for OpenAIEmbedder — OpenAI client is mocked."""
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "test",
    "OPENAI_MODEL": "gpt-4o",
}):
    from knowa.embedders.openai import OpenAIEmbedder


def _mock_embedding(vector):
    e = MagicMock()
    e.embedding = vector
    return e


def _make_embedder(dimensions=8, batch_size=100):
    return OpenAIEmbedder(
        api_key="sk-test",
        model="text-embedding-3-small",
        dimensions=dimensions,
        batch_size=batch_size,
    )


# ── basic behaviour ───────────────────────────────────────────────────────────

def test_embed_empty_list_returns_empty():
    embedder = _make_embedder()
    assert embedder.embed([]) == []


def test_embed_returns_one_vector_per_text():
    embedder = _make_embedder(dimensions=4)
    fake_response = MagicMock()
    fake_response.data = [_mock_embedding([0.1, 0.2, 0.3, 0.4])]

    with patch.object(embedder, "_get_client") as mock_client:
        mock_client.return_value.embeddings.create.return_value = fake_response
        result = embedder.embed(["hello world"])

    assert len(result) == 1
    assert len(result[0]) == 4


def test_embed_calls_openai_with_correct_model():
    embedder = _make_embedder()
    fake_response = MagicMock()
    fake_response.data = [_mock_embedding([0.1] * 8)]

    with patch.object(embedder, "_get_client") as mock_client:
        mock_client.return_value.embeddings.create.return_value = fake_response
        embedder.embed(["text"])

    call_kwargs = mock_client.return_value.embeddings.create.call_args[1]
    assert call_kwargs["model"] == "text-embedding-3-small"
    assert call_kwargs["dimensions"] == 8


def test_embed_batches_large_input():
    embedder = _make_embedder(dimensions=4, batch_size=2)
    texts = ["a", "b", "c", "d", "e"]  # 5 texts, batch_size=2 → 3 API calls

    def _fake_create(**kwargs):
        resp = MagicMock()
        resp.data = [_mock_embedding([0.1] * 4) for _ in kwargs["input"]]
        return resp

    with patch.object(embedder, "_get_client") as mock_client:
        mock_client.return_value.embeddings.create.side_effect = _fake_create
        result = embedder.embed(texts)

    assert len(result) == 5
    assert mock_client.return_value.embeddings.create.call_count == 3


def test_dimensions_attribute_set():
    embedder = _make_embedder(dimensions=512)
    assert embedder.dimensions == 512


def test_embedder_satisfies_protocol():
    from knowa.embedders.base import Embedder
    embedder = _make_embedder()
    assert isinstance(embedder, Embedder)
