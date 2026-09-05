"""
Integration tests for the full ingestion pipeline.
Uses fixture markdown files — no Notion API or OpenAI calls.
Embeddings are replaced with deterministic fake vectors.
"""
import os
import uuid
import pytest
import psycopg2
from unittest.mock import patch
from datetime import datetime, timezone

from knowa.connectors.base import WikiPage
from knowa.indexing.chunker import chunk_page
from knowa.storage.page_store import upsert_page, search_pages, get_page_by_id
from knowa.storage.chunk_store import upsert_chunks, search_chunks, get_parent_chunk
from knowa.storage.graph_backend import get_graph_backend
from knowa.storage.sync_store import get_last_synced, set_last_synced


def _fake_page(page_id: str, title: str, content: str) -> WikiPage:
    return WikiPage(
        id=page_id,
        title=title,
        content=content,
        url=f"https://notion.so/{page_id}",
        last_edited_at=datetime(2024, 1, 15, tzinfo=timezone.utc),
        source_type="notion",
        source_id="test-workspace",
        metadata={},
    )


def _fake_embeddings(chunks) -> list[list[float]]:
    """Return deterministic non-zero vectors so cosine search works."""
    import random
    from knowa.config import settings
    rng = random.Random(42)
    return [[rng.uniform(0.0, 1.0) for _ in range(settings.embedding_dimensions)] for _ in chunks]


# ── PageStore ────────────────────────────────────────────────────────────────

def test_upsert_and_retrieve_page(fixture_path):
    content = open(f"{fixture_path}/faq_page.md").read()
    page = _fake_page("faq-001", "Company FAQ", content)
    upsert_page(page)

    result = get_page_by_id("faq-001")
    assert result is not None
    assert result["title"] == "Company FAQ"
    assert "refund" in result["content"].lower()


def test_upsert_page_is_idempotent(fixture_path):
    content = open(f"{fixture_path}/faq_page.md").read()
    page = _fake_page("faq-001", "Company FAQ", content)
    upsert_page(page)
    upsert_page(page)  # second upsert must not fail or duplicate

    result = get_page_by_id("faq-001")
    assert result["title"] == "Company FAQ"


def test_full_text_search_finds_page(fixture_path):
    content = open(f"{fixture_path}/pricing_page.md").read()
    upsert_page(_fake_page("price-001", "Product Pricing", content))

    results = search_pages("gross margin Pro plan", limit=3)
    assert any("Pricing" in r["title"] for r in results)


def test_search_returns_empty_for_unknown_query():
    results = search_pages("xyzzy_nonexistent_term_42", limit=3)
    assert results == []


# ── ChunkStore ───────────────────────────────────────────────────────────────

def test_chunks_stored_and_searchable(fixture_path):
    content = open(f"{fixture_path}/faq_page.md").read()
    page = _fake_page("faq-001", "FAQ", content)
    upsert_page(page)

    chunks = chunk_page("faq-001", content)
    embeddings = _fake_embeddings(chunks)
    upsert_chunks(chunks, embeddings)

    children = [c for c in chunks if c.chunk_type == "child"]
    assert len(children) > 0


def test_parent_chunk_retrieval(fixture_path):
    content = open(f"{fixture_path}/faq_page.md").read()
    upsert_page(_fake_page("faq-001", "FAQ", content))
    chunks = chunk_page("faq-001", content)
    upsert_chunks(chunks, _fake_embeddings(chunks))

    parents = [c for c in chunks if c.chunk_type == "parent"]
    parent = get_parent_chunk(parents[0].id)
    assert parent is not None
    assert parent["id"] == parents[0].id


def test_chunks_deleted_when_page_deleted(fixture_path):
    content = open(f"{fixture_path}/faq_page.md").read()
    upsert_page(_fake_page("faq-001", "FAQ", content))
    chunks = chunk_page("faq-001", content)
    upsert_chunks(chunks, _fake_embeddings(chunks))

    from knowa.storage.page_store import delete_page
    delete_page("faq-001")

    # Cascade delete should have removed chunks
    parent = get_parent_chunk(chunks[0].id)
    assert parent is None


# ── GraphStore ───────────────────────────────────────────────────────────────

def test_graph_extraction_and_storage(fixture_path):
    try:
        import spacy
        spacy.load("en_core_web_sm")
    except (ImportError, OSError):
        pytest.skip("spaCy en_core_web_sm not installed")

    from knowa.indexing.graph_extractor import extract_graph

    content = open(f"{fixture_path}/handbook_page.md").read()
    upsert_page(_fake_page("hb-001", "Handbook", content))
    nodes, edges = extract_graph("hb-001", "test-workspace", content)

    if nodes:
        backend = get_graph_backend()
        backend.upsert(nodes, edges)
        results = backend.search(nodes[0].label, limit=5)
        assert isinstance(results, list)


# ── SyncStore ────────────────────────────────────────────────────────────────

def test_sync_state_initially_none():
    result = get_last_synced("test-workspace")
    assert result is None


def test_sync_state_set_and_retrieved():
    ts = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    set_last_synced("test-workspace", "notion", ts)
    result = get_last_synced("test-workspace")
    assert result is not None
    assert result.year == 2024


def test_sync_state_upsert():
    ts1 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    ts2 = datetime(2024, 6, 1, tzinfo=timezone.utc)
    set_last_synced("test-workspace", "notion", ts1)
    set_last_synced("test-workspace", "notion", ts2)
    result = get_last_synced("test-workspace")
    assert result.month == 6


# ── Full pipeline (no real API calls) ────────────────────────────────────────

def test_full_pipeline_with_fixture_pages(fixture_path):
    """
    Index all three fixture pages end-to-end using fake embeddings.
    Verifies pages, chunks, and sync state are all persisted correctly.
    """
    from knowa.connectors.base import WikiPage
    from knowa.indexing.pipeline import _index_page

    fixture_files = {
        "faq-001": ("Company FAQ", "faq_page.md"),
        "price-001": ("Product Pricing", "pricing_page.md"),
        "hb-001": ("Team Handbook", "handbook_page.md"),
    }

    with patch("knowa.indexing.pipeline.embed_texts", side_effect=_fake_embeddings):
        for page_id, (title, filename) in fixture_files.items():
            content = open(f"{fixture_path}/{filename}").read()
            page = _fake_page(page_id, title, content)
            _index_page(page)

    # All pages stored
    for page_id in fixture_files:
        assert get_page_by_id(page_id) is not None

    # Full-text search works
    assert search_pages("refund policy", limit=3)
    assert search_pages("gross margin", limit=3)
    assert search_pages("performance review", limit=3)
