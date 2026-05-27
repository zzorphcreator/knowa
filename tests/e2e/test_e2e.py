"""
End-to-end tests against real Notion pages, real OpenAI, real PostgreSQL.

Prerequisites:
  1. Create the three test pages in Notion (see notion_test_pages.md)
  2. Connect your Knowa integration to each page
  3. Set these env vars (in addition to the standard ones in .env):
       TEST_DATABASE_URL=postgresql://...
       TEST_NOTION_FAQ_PAGE_ID=<32-char id>
       TEST_NOTION_PRICING_PAGE_ID=<32-char id>
       TEST_NOTION_HANDBOOK_PAGE_ID=<32-char id>

Run:
  pytest tests/e2e/ -v -s
"""
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest

# ── Skip the entire module if required env vars are absent ───────────────────
REQUIRED = ["NOTION_API_KEY", "OPENAI_API_KEY", "TEST_DATABASE_URL",
            "TEST_NOTION_FAQ_PAGE_ID", "TEST_NOTION_PRICING_PAGE_ID",
            "TEST_NOTION_HANDBOOK_PAGE_ID"]
missing = [v for v in REQUIRED if not os.getenv(v)]
if missing:
    pytest.skip(
        f"E2E tests skipped — missing env vars: {', '.join(missing)}\n"
        "See tests/e2e/notion_test_pages.md for setup instructions.",
        allow_module_level=True,
    )

os.environ["DATABASE_URL"] = os.environ["TEST_DATABASE_URL"]
os.environ.setdefault("API_KEY", "e2e-test-key")
os.environ.setdefault("OPENAI_MODEL", "gpt-4o")

FAQ_ID      = os.environ["TEST_NOTION_FAQ_PAGE_ID"]
PRICING_ID  = os.environ["TEST_NOTION_PRICING_PAGE_ID"]
HANDBOOK_ID = os.environ["TEST_NOTION_HANDBOOK_PAGE_ID"]


@pytest.fixture(scope="module", autouse=True)
def index_test_pages():
    """Index all three test pages once before any E2E test runs."""
    from knowa.storage.db import run_migrations
    from knowa.connectors.notion import NotionConnector
    from knowa.indexing.pipeline import _index_page

    run_migrations()

    connector = NotionConnector(api_key=os.environ["NOTION_API_KEY"])
    for page_id in [FAQ_ID, PRICING_ID, HANDBOOK_ID]:
        page = connector.fetch_page(page_id)
        _index_page(page)
        print(f"  ✓ Indexed: {page.title}")


# ── PageIndex tests ───────────────────────────────────────────────────────────

def test_faq_page_indexed():
    from knowa.storage.page_store import get_page_by_id
    page = get_page_by_id(FAQ_ID)
    assert page is not None
    assert "FAQ" in page["title"]


def test_pricing_page_indexed():
    from knowa.storage.page_store import get_page_by_id
    page = get_page_by_id(PRICING_ID)
    assert page is not None
    assert "Pricing" in page["title"]


def test_fts_finds_faq_page():
    from knowa.storage.page_store import search_pages
    results = search_pages("refund window 47 days", limit=3)
    assert any(r["id"] == FAQ_ID for r in results), f"FAQ page not found in: {results}"


def test_fts_finds_pricing_page():
    from knowa.storage.page_store import search_pages
    results = search_pages("Test-Pro gross margin", limit=3)
    assert any(r["id"] == PRICING_ID for r in results), f"Pricing page not found: {results}"


# ── Chunk/vector tests ────────────────────────────────────────────────────────

def test_chunks_created_for_faq():
    import psycopg2
    conn = psycopg2.connect(os.environ["TEST_DATABASE_URL"])
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM chunks WHERE page_id = %s AND chunk_type = 'child'", (FAQ_ID,))
        count = cur.fetchone()[0]
    conn.close()
    assert count > 0, "No child chunks found for FAQ page"


# ── Retrieval / answer quality tests ─────────────────────────────────────────

def test_query_refund_policy_mentions_47_days():
    from knowa.retrieval.hybrid import query
    result = query("What is the refund window?", response_mode="with_citations")
    assert "47" in result["answer"], f"Expected '47' in answer: {result['answer']}"


def test_query_pro_plan_user_count():
    from knowa.retrieval.hybrid import query
    result = query("How many users does the Pro plan support?", response_mode="with_citations")
    assert "17" in result["answer"], f"Expected '17' in answer: {result['answer']}"


def test_query_pro_plan_gross_margin():
    from knowa.retrieval.hybrid import query
    result = query("What is the gross margin on the Test-Pro plan?", response_mode="with_citations")
    assert "51" in result["answer"], f"Expected '51%' in answer: {result['answer']}"


def test_query_performance_review_dimensions():
    from knowa.retrieval.hybrid import query
    result = query("How many dimensions are in the performance review?", response_mode="with_citations")
    assert "5" in result["answer"] or "five" in result["answer"].lower(), \
        f"Expected '5' or 'five' in answer: {result['answer']}"


def test_query_pto_days():
    from knowa.retrieval.hybrid import query
    result = query("How many PTO days are allowed per year?", response_mode="with_citations")
    assert "22" in result["answer"], f"Expected '22' in answer: {result['answer']}"


def test_citations_reference_correct_page():
    from knowa.retrieval.hybrid import query
    result = query("What is the test cancellation code?", response_mode="with_citations")
    citations = result.get("citations", [])
    assert citations, "No citations returned"
    page_ids = [c["page_id"] for c in citations]
    assert FAQ_ID in page_ids, f"FAQ page not cited. Got: {page_ids}"


def test_response_mode_answer_only_has_no_citations():
    from knowa.retrieval.hybrid import query
    result = query("What is the refund window?", response_mode="answer_only")
    assert "citations" not in result or result.get("citations") is None


def test_response_mode_full_has_all_fields():
    from knowa.retrieval.hybrid import query
    result = query("What is the refund window?", response_mode="full")
    assert "answer" in result
    assert "citations" in result
    assert "chunks" in result


# ── Incremental sync test ─────────────────────────────────────────────────────

def test_incremental_sync_does_not_reindex_unchanged_pages():
    """
    After initial index, incremental sync of the same workspace should
    process 0 pages (none changed since we just indexed them).
    """
    from knowa.connectors.notion import NotionConnector
    from knowa.indexing.pipeline import run_incremental_sync
    from knowa.storage.sync_store import set_last_synced
    from datetime import datetime, timezone

    # Set last_synced to NOW so no pages appear as "changed"
    set_last_synced("default", "notion", datetime.now(timezone.utc))

    connector = NotionConnector(api_key=os.environ["NOTION_API_KEY"])
    stats = run_incremental_sync(connector)

    assert stats["indexed"] == 0, f"Expected 0 pages re-indexed, got {stats['indexed']}"
