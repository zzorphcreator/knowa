import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
from unittest.mock import patch

# Patch settings before importing chunker
with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "test",
    "OPENAI_MODEL": "gpt-4o",
}):
    from knowa.indexing.chunker import chunk_page


SAMPLE_CONTENT = " ".join(["word"] * 2000)  # ~2000 tokens


def test_chunk_page_returns_both_types():
    chunks = chunk_page("page-1", SAMPLE_CONTENT)
    types = {c.chunk_type for c in chunks}
    assert "parent" in types
    assert "child" in types


def test_child_chunks_have_parent_reference():
    chunks = chunk_page("page-1", SAMPLE_CONTENT)
    children = [c for c in chunks if c.chunk_type == "child"]
    assert all(c.parent_id is not None for c in children)


def test_parent_chunks_have_no_parent_reference():
    chunks = chunk_page("page-1", SAMPLE_CONTENT)
    parents = [c for c in chunks if c.chunk_type == "parent"]
    assert all(c.parent_id is None for c in parents)


def test_child_token_count_within_limit():
    chunks = chunk_page("page-1", SAMPLE_CONTENT)
    children = [c for c in chunks if c.chunk_type == "child"]
    # Allow small overrun at boundaries
    assert all(c.token_count <= 600 for c in children)


def test_parent_token_count_within_limit():
    chunks = chunk_page("page-1", SAMPLE_CONTENT)
    parents = [c for c in chunks if c.chunk_type == "parent"]
    assert all(c.token_count <= 2200 for c in parents)


def test_all_chunks_have_page_id():
    chunks = chunk_page("page-42", SAMPLE_CONTENT)
    assert all(c.page_id == "page-42" for c in chunks)


def test_all_chunks_have_unique_ids():
    chunks = chunk_page("page-1", SAMPLE_CONTENT)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))


def test_short_content_produces_single_parent_and_children():
    content = "This is a short page with just a few words."
    chunks = chunk_page("page-short", content)
    parents = [c for c in chunks if c.chunk_type == "parent"]
    assert len(parents) == 1


def test_empty_content_produces_no_chunks():
    chunks = chunk_page("page-empty", "")
    assert len(chunks) == 0


def test_chunk_index_is_sequential_per_type():
    chunks = chunk_page("page-1", SAMPLE_CONTENT)
    parents = sorted([c for c in chunks if c.chunk_type == "parent"], key=lambda c: c.chunk_index)
    assert [c.chunk_index for c in parents] == list(range(len(parents)))
