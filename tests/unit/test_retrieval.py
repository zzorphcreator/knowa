"""Unit tests for retrieval/hybrid pure functions — no DB or OpenAI calls."""
import os
import sys
import time
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

if "spacy" not in sys.modules:
    sys.modules["spacy"] = MagicMock()

with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "test",
    "OPENAI_MODEL": "gpt-4o",
}):
    from knowa.retrieval.hybrid import _extract_search_terms, _get_token_stats_cached


# ── _extract_search_terms ─────────────────────────────────────────────────────

def test_short_words_filtered():
    terms = _extract_search_terms("how do I get the results")
    # "how", "do", "get", "the" are ≤ 3 chars
    short = [t for t in terms if len(t) <= 3]
    assert short == []


def test_long_words_kept():
    terms = _extract_search_terms("configure authentication endpoint")
    assert "configure" in terms
    assert "authentication" in terms
    assert "endpoint" in terms


def test_duplicates_removed():
    terms = _extract_search_terms("error error error handling")
    assert terms.count("error") == 1


def test_case_insensitive_deduplication():
    terms = _extract_search_terms("Error error ERROR")
    # All three are the same word — only one should appear
    lower_terms = [t.lower() for t in terms]
    assert lower_terms.count("error") == 1


def test_punctuation_stripped():
    terms = _extract_search_terms("failed, retry. timeout?")
    joined = " ".join(terms)
    assert "," not in joined
    assert "." not in joined
    assert "?" not in joined


def test_empty_string_returns_empty():
    assert _extract_search_terms("") == []


def test_only_short_words_returns_empty():
    assert _extract_search_terms("a to be or") == []


def test_preserves_original_casing_of_first_occurrence():
    terms = _extract_search_terms("OpenAI openai")
    # First occurrence wins; "OpenAI" should be in the list, not "openai"
    assert "OpenAI" in terms


# ── _get_token_stats_cached ───────────────────────────────────────────────────

def _fake_stats(source_id=None):
    return {"embedded_tokens": 100, "full_content_tokens": 500}


def test_cache_returns_same_object_within_ttl():
    with patch("knowa.retrieval.hybrid.get_token_stats", side_effect=_fake_stats) as mock_stats:
        # Reset cache state
        import knowa.retrieval.hybrid as h
        h._stats_cache.clear()
        h._stats_cache_ts = 0.0

        r1 = _get_token_stats_cached()
        r2 = _get_token_stats_cached()

    # get_token_stats should be called only once; second call hits cache
    assert mock_stats.call_count == 1
    assert r1 == r2


def test_cache_expires_after_ttl():
    import knowa.retrieval.hybrid as h
    tick = [0.0]

    def _monotonic():
        return tick[0]

    with patch("knowa.retrieval.hybrid.get_token_stats", side_effect=_fake_stats) as mock_stats, \
         patch("knowa.retrieval.hybrid.time.monotonic", side_effect=_monotonic):
        h._stats_cache.clear()
        h._stats_cache_ts = 0.0

        tick[0] = 0.0
        _get_token_stats_cached()          # miss — fetches

        tick[0] = h._STATS_TTL + 1        # advance past TTL
        _get_token_stats_cached()          # miss again — fetches

    assert mock_stats.call_count == 2


def test_different_source_ids_cached_separately():
    call_count = [0]

    def _stats(source_id=None):
        call_count[0] += 1
        return {"embedded_tokens": call_count[0]}

    with patch("knowa.retrieval.hybrid.get_token_stats", side_effect=_stats):
        import knowa.retrieval.hybrid as h
        h._stats_cache.clear()
        h._stats_cache_ts = time.monotonic()

        r1 = _get_token_stats_cached(source_id="src-a")
        r2 = _get_token_stats_cached(source_id="src-b")
        r3 = _get_token_stats_cached(source_id="src-a")  # should hit cache

    assert r1 != r2
    assert call_count[0] == 2  # src-a and src-b each fetched once
