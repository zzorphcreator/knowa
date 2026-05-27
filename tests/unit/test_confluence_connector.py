import os
import sys
import pytest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "test",
    "OPENAI_MODEL": "gpt-4o",
}):
    try:
        from knowa.connectors.confluence import ConfluenceConnector, _storage_to_markdown
        CONFLUENCE_AVAILABLE = True
    except ImportError:
        CONFLUENCE_AVAILABLE = False
        ConfluenceConnector = None
        _storage_to_markdown = None

pytestmark = pytest.mark.skipif(
    not CONFLUENCE_AVAILABLE, reason="markdownify/requests not installed"
)


# ── _storage_to_markdown ──────────────────────────────────────────────────────

def test_plain_paragraph():
    assert "Hello world" in _storage_to_markdown("<p>Hello world</p>")


def test_heading_converted():
    assert "# My Title" in _storage_to_markdown("<h1>My Title</h1>")


def test_bold_converted():
    assert "bold" in _storage_to_markdown("<p><strong>bold</strong></p>")


def test_code_macro_with_language():
    html = """
    <ac:structured-macro ac:name="code">
      <ac:parameter ac:name="language">python</ac:parameter>
      <ac:plain-text-body><![CDATA[print("hello")]]></ac:plain-text-body>
    </ac:structured-macro>
    """
    assert 'print("hello")' in _storage_to_markdown(html)


def test_code_macro_without_language():
    html = """
    <ac:structured-macro ac:name="code">
      <ac:plain-text-body><![CDATA[SELECT 1]]></ac:plain-text-body>
    </ac:structured-macro>
    """
    assert "SELECT 1" in _storage_to_markdown(html)


def test_cdata_stripped_from_code_body():
    html = """
    <ac:structured-macro ac:name="code">
      <ac:plain-text-body><![CDATA[x = 1]]></ac:plain-text-body>
    </ac:structured-macro>
    """
    result = _storage_to_markdown(html)
    assert "CDATA" not in result
    assert "x = 1" in result


def test_images_stripped():
    result = _storage_to_markdown("<p>Text</p><img src='photo.png'/>")
    assert "src" not in result
    assert "Text" in result


def test_empty_html_returns_empty():
    assert _storage_to_markdown("") == ""


def test_list_items_converted():
    result = _storage_to_markdown("<ul><li>Item one</li><li>Item two</li></ul>")
    assert "Item one" in result
    assert "Item two" in result


# ── ConfluenceConnector properties ───────────────────────────────────────────

def test_source_type():
    conn = ConfluenceConnector("https://myco.atlassian.net", "u@x.com", "token", "ENG")
    assert conn.source_type == "confluence"


def test_source_id_format():
    conn = ConfluenceConnector("https://myco.atlassian.net", "u@x.com", "token", "eng")
    assert conn.source_id == "myco.atlassian.net/ENG"


def test_source_id_strips_trailing_slash():
    conn = ConfluenceConnector("https://myco.atlassian.net/", "u", "t", "DEV")
    assert conn.source_id == "myco.atlassian.net/DEV"


def test_get_deleted_since_always_empty():
    from datetime import datetime, timezone
    conn = ConfluenceConnector("https://x.atlassian.net", "u", "t", "K")
    assert list(conn.get_deleted_since(datetime.now(timezone.utc))) == []
