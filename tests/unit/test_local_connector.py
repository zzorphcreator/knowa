import os
import sys
import pytest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "test",
    "OPENAI_MODEL": "gpt-4o",
}):
    from knowa.connectors.local import (
        LocalDirectoryConnector,
        SUPPORTED_EXTENSIONS,
        _extract_csv,
        _extract_json,
        _extract_text,
    )


# ── constructor ───────────────────────────────────────────────────────────────

def test_rejects_nonexistent_path():
    with pytest.raises(ValueError):
        LocalDirectoryConnector("/nonexistent/path/xyz")


def test_rejects_file_path(tmp_path):
    f = tmp_path / "file.txt"
    f.write_text("hello")
    with pytest.raises(ValueError):
        LocalDirectoryConnector(str(f))


def test_source_type(tmp_path):
    assert LocalDirectoryConnector(str(tmp_path)).source_type == "local"


def test_source_id_is_absolute(tmp_path):
    conn = LocalDirectoryConnector(str(tmp_path))
    assert os.path.isabs(conn.source_id)


# ── file filtering ────────────────────────────────────────────────────────────

def test_supported_extensions_set():
    assert ".md" in SUPPORTED_EXTENSIONS
    assert ".txt" in SUPPORTED_EXTENSIONS
    assert ".pdf" in SUPPORTED_EXTENSIONS
    assert ".docx" in SUPPORTED_EXTENSIONS
    assert ".json" in SUPPORTED_EXTENSIONS
    assert ".csv" in SUPPORTED_EXTENSIONS


def test_unsupported_extensions_excluded(tmp_path):
    (tmp_path / "script.py").write_text("x = 1")
    (tmp_path / "keep.md").write_text("# hi")
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert len(pages) == 1
    assert pages[0].title == "Keep"


def test_nested_files_found(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "nested.txt").write_text("content")
    (tmp_path / "top.txt").write_text("content")
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert len(pages) == 2


# ── title derivation ──────────────────────────────────────────────────────────

def test_title_from_underscores(tmp_path):
    (tmp_path / "my_awesome_doc.txt").write_text("x")
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert pages[0].title == "My Awesome Doc"


def test_title_from_dashes(tmp_path):
    (tmp_path / "getting-started.md").write_text("# hi")
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert pages[0].title == "Getting Started"


# ── page fields ───────────────────────────────────────────────────────────────

def test_page_source_type_and_id(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    conn = LocalDirectoryConnector(str(tmp_path))
    pages = list(conn.fetch_all_pages())
    assert pages[0].source_type == "local"
    assert pages[0].source_id == conn.source_id


def test_page_url_is_file_uri(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert pages[0].url.startswith("file://")


def test_page_metadata_contains_file_type(tmp_path):
    (tmp_path / "doc.md").write_text("# hi")
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert pages[0].metadata["file_type"] == ".md"


# ── content extraction ────────────────────────────────────────────────────────

def test_nul_bytes_stripped(tmp_path):
    (tmp_path / "bad.txt").write_bytes(b"hello\x00world")
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert "\x00" not in pages[0].content
    assert "hello" in pages[0].content


def test_txt_content_returned_as_is(tmp_path):
    (tmp_path / "note.txt").write_text("some notes here")
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert pages[0].content == "some notes here"


def test_json_valid_pretty_printed(tmp_path):
    (tmp_path / "data.json").write_text('{"key": "value", "num": 42}')
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert '"key": "value"' in pages[0].content
    assert '"num": 42' in pages[0].content


def test_json_invalid_falls_back_to_raw(tmp_path):
    (tmp_path / "bad.json").write_text("not json at all")
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert pages[0].content == "not json at all"


def test_json_nested_object(tmp_path):
    (tmp_path / "nested.json").write_text('{"a": {"b": [1, 2, 3]}}')
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert '"b"' in pages[0].content


# ── csv extraction ───────────────────────────────────────────────────────────

def test_csv_with_headers(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("Name,Role\nAlice,Engineer\nBob,Designer")
    result = _extract_csv(f)
    assert "Name: Alice" in result
    assert "Role: Engineer" in result
    assert "Name: Bob" in result
    assert "Role: Designer" in result


def test_csv_rows_separated_by_blank_line(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("Name,Role\nAlice,Engineer\nBob,Designer")
    blocks = _extract_csv(f).split("\n\n")
    assert len(blocks) == 2


def test_csv_empty_cells_omitted(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("Name,Role,Team\nAlice,,Backend")
    result = _extract_csv(f)
    assert "Role" not in result
    assert "Name: Alice" in result
    assert "Team: Backend" in result


def test_csv_headers_only(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("Name,Role,Team")
    result = _extract_csv(f)
    assert "Name" in result
    assert "Role" in result


def test_csv_empty_file(tmp_path):
    f = tmp_path / "empty.csv"
    f.write_text("")
    assert _extract_csv(f) == ""


def test_csv_headerless_uses_column_fallback(tmp_path):
    # Row wider than headers: extra columns get Column_N labels
    f = tmp_path / "data.csv"
    f.write_text("A,B\n1,2,3")
    result = _extract_csv(f)
    assert "Column_3: 3" in result


def test_csv_indexed_as_page(tmp_path):
    (tmp_path / "employees.csv").write_text("Name,Dept\nAlice,Eng")
    pages = list(LocalDirectoryConnector(str(tmp_path)).fetch_all_pages())
    assert len(pages) == 1
    assert pages[0].metadata["file_type"] == ".csv"
    assert "Name: Alice" in pages[0].content


# ── extract_json directly ─────────────────────────────────────────────────────

def test_extract_json_valid(tmp_path):
    f = tmp_path / "d.json"
    f.write_text('{"x": 1}')
    result = _extract_json(f)
    assert '"x": 1' in result


def test_extract_json_invalid_returns_raw(tmp_path):
    f = tmp_path / "d.json"
    f.write_text("bad json")
    assert _extract_json(f) == "bad json"


# ── incremental sync ──────────────────────────────────────────────────────────

def test_get_changed_since_filters_by_mtime(tmp_path):
    old = tmp_path / "old.txt"
    new = tmp_path / "new.txt"
    old.write_text("old")
    new.write_text("new")

    past = datetime.now(timezone.utc) - timedelta(hours=2)
    os.utime(str(old), (past.timestamp(), past.timestamp()))

    cutoff = datetime.now(timezone.utc) - timedelta(hours=1)
    conn = LocalDirectoryConnector(str(tmp_path))
    changed = list(conn.get_changed_since(cutoff))
    assert len(changed) == 1
    assert changed[0].title == "New"


def test_get_changed_since_empty_when_all_old(tmp_path):
    f = tmp_path / "old.txt"
    f.write_text("old")
    past = datetime.now(timezone.utc) - timedelta(hours=2)
    os.utime(str(f), (past.timestamp(), past.timestamp()))

    cutoff = datetime.now(timezone.utc) - timedelta(hours=1)
    changed = list(LocalDirectoryConnector(str(tmp_path)).get_changed_since(cutoff))
    assert changed == []


# ── fetch_page ────────────────────────────────────────────────────────────────

def test_fetch_page_returns_correct_page(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("hello world")
    conn = LocalDirectoryConnector(str(tmp_path))
    page = conn.fetch_page(str(f))
    assert page.content == "hello world"
    assert page.id == str(f)


# ── broken files don't crash the iterator ─────────────────────────────────────

def test_bad_file_skipped_in_fetch_all(tmp_path):
    good = tmp_path / "good.txt"
    good.write_text("ok")
    bad = tmp_path / "bad.txt"
    bad.write_text("ok")

    conn = LocalDirectoryConnector(str(tmp_path))
    with patch("knowa.connectors.local._extract_text", side_effect=[Exception("boom"), "ok"]):
        pages = list(conn.fetch_all_pages())
    assert len(pages) == 1
