import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone

with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "test",
    "OPENAI_MODEL": "gpt-4o",
}):
    from knowa.connectors.notion import NotionConnector, _blocks_to_markdown, _rich_text


# ── _rich_text ──────────────────────────────────────────────────────────────

def test_rich_text_concatenates_plain_text():
    blocks = [{"plain_text": "Hello "}, {"plain_text": "world"}]
    assert _rich_text(blocks) == "Hello world"


def test_rich_text_empty():
    assert _rich_text([]) == ""


# ── _blocks_to_markdown ──────────────────────────────────────────────────────

def _rt(text):
    return [{"plain_text": text}]


def test_paragraph_block():
    blocks = [{"type": "paragraph", "paragraph": {"rich_text": _rt("Hello")}}]
    assert _blocks_to_markdown(blocks) == "Hello"


def test_heading_1():
    blocks = [{"type": "heading_1", "heading_1": {"rich_text": _rt("Title")}}]
    assert _blocks_to_markdown(blocks) == "# Title"


def test_heading_2():
    blocks = [{"type": "heading_2", "heading_2": {"rich_text": _rt("Sub")}}]
    assert _blocks_to_markdown(blocks) == "## Sub"


def test_bulleted_list():
    blocks = [{"type": "bulleted_list_item", "bulleted_list_item": {"rich_text": _rt("Item")}}]
    assert _blocks_to_markdown(blocks) == "- Item"


def test_numbered_list():
    blocks = [{"type": "numbered_list_item", "numbered_list_item": {"rich_text": _rt("Step")}}]
    assert _blocks_to_markdown(blocks) == "1. Step"


def test_code_block():
    blocks = [{"type": "code", "code": {"rich_text": _rt("x = 1"), "language": "python"}}]
    result = _blocks_to_markdown(blocks)
    assert "```python" in result
    assert "x = 1" in result


def test_unknown_block_type_is_skipped():
    blocks = [{"type": "unsupported_future_type", "unsupported_future_type": {}}]
    assert _blocks_to_markdown(blocks) == ""


def test_divider_block():
    blocks = [{"type": "divider", "divider": {}}]
    assert _blocks_to_markdown(blocks) == "---"


# ── NotionConnector.source_type / source_id ──────────────────────────────────

def test_source_type():
    with patch("knowa.connectors.notion.Client"):
        connector = NotionConnector(api_key="secret_test", workspace_id="my-ws")
    assert connector.source_type == "notion"


def test_source_id():
    with patch("knowa.connectors.notion.Client"):
        connector = NotionConnector(api_key="secret_test", workspace_id="my-ws")
    assert connector.source_id == "my-ws"


# ── NotionConnector.fetch_all_pages (mocked API) ─────────────────────────────

def _mock_page(page_id="page-1", title="Test Page"):
    return {
        "id": page_id,
        "object": "page",
        "url": f"https://notion.so/{page_id}",
        "last_edited_time": "2024-01-15T10:00:00.000Z",
        "properties": {
            "title": {
                "type": "title",
                "title": [{"plain_text": title}],
            }
        },
    }


def test_fetch_all_pages_yields_wiki_pages():
    with patch("knowa.connectors.notion.Client") as MockClient:
        client = MockClient.return_value
        client.search.return_value = {
            "results": [_mock_page("p1", "FAQ"), _mock_page("p2", "Pricing")],
            "has_more": False,
        }
        client.blocks.children.list.return_value = {
            "results": [{"type": "paragraph", "paragraph": {"rich_text": _rt("Content")}}],
            "has_more": False,
        }
        connector = NotionConnector(api_key="secret_test")
        pages = list(connector.fetch_all_pages())

    assert len(pages) == 2
    assert pages[0].title == "FAQ"
    assert pages[1].title == "Pricing"
    assert pages[0].source_type == "notion"


def test_fetch_all_pages_handles_api_pagination():
    with patch("knowa.connectors.notion.Client") as MockClient:
        client = MockClient.return_value
        client.search.side_effect = [
            {"results": [_mock_page("p1")], "has_more": True, "next_cursor": "cursor-1"},
            {"results": [_mock_page("p2")], "has_more": False},
        ]
        client.blocks.children.list.return_value = {"results": [], "has_more": False}
        connector = NotionConnector(api_key="secret_test")
        pages = list(connector.fetch_all_pages())

    assert len(pages) == 2


def test_fetch_page_returns_correct_page():
    with patch("knowa.connectors.notion.Client") as MockClient:
        client = MockClient.return_value
        client.pages.retrieve.return_value = _mock_page("p1", "My Page")
        client.blocks.children.list.return_value = {
            "results": [{"type": "paragraph", "paragraph": {"rich_text": _rt("Body text")}}],
            "has_more": False,
        }
        connector = NotionConnector(api_key="secret_test")
        page = connector.fetch_page("p1")

    assert page.id == "p1"
    assert page.title == "My Page"
    assert "Body text" in page.content


def test_bad_page_is_skipped_in_fetch_all():
    with patch("knowa.connectors.notion.Client") as MockClient:
        client = MockClient.return_value
        client.search.return_value = {
            "results": [_mock_page("good"), {"id": "bad", "object": "page"}],
            "has_more": False,
        }
        client.blocks.children.list.return_value = {"results": [], "has_more": False}
        # Make bad page raise on retrieve-like calls
        client.pages.retrieve.side_effect = Exception("API error")
        connector = NotionConnector(api_key="secret_test")
        # Should not raise — bad pages are skipped
        pages = list(connector.fetch_all_pages())
    assert len(pages) >= 1
