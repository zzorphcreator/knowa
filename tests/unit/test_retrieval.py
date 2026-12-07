"""Unit tests for retrieval/hybrid pure functions — no DB or OpenAI calls."""
import os
import sys
import time
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

# Import the real spaCy when present; only stub it when genuinely absent. A bare
# `"spacy" not in sys.modules` check installs the mock whenever spacy merely hasn't been
# imported yet, and that mock leaks into every module importing spacy afterwards.
try:
    import spacy  # noqa: F401
except ImportError:
    sys.modules["spacy"] = MagicMock()

with patch.dict(os.environ, {
    "DATABASE_URL": "postgresql://x:x@localhost/x",
    "OPENAI_API_KEY": "sk-test",
    "API_KEY": "test",
    "OPENAI_MODEL": "gpt-4o",
}):
    from knowa.retrieval.hybrid import (
        _SOURCES_PATTERN,
        _TAIL_SIZE,
        _build_result,
        _extract_cited_sources,
        _extract_search_terms,
        _get_token_stats_cached,
        _prepare_query,
    )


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


# ── _build_result token accounting ────────────────────────────────────────────

def _prepared(page_context="", graph_context="", rag_tokens=100, use_index=True):
    return {
        "use_index": use_index,
        "numbered_sources": [],
        "child_results": [],
        "page_cache": {},
        "page_results": [],
        "graph_results": [],
        "rag_tokens": rag_tokens,
        "page_context": page_context,
        "graph_context": graph_context,
    }


@contextmanager
def _stubbed_db_stats(full_content_tokens=500):
    with patch(
        "knowa.retrieval.hybrid._get_token_stats_cached",
        return_value={"full_content_tokens": full_content_tokens},
    ):
        yield


def test_graph_context_counts_toward_context_tokens_used():
    """Regression: context_tokens_used summed rag + page only, so the
    ### Entity Relationships block was invisible in reported token stats."""
    with _stubbed_db_stats():
        result = _build_result(
            _prepared(page_context="y" * 40, graph_context="x" * 80, rag_tokens=100),
            raw_answer="an answer",
            response_mode="answer_only",
            source_id=None,
            debug=False,
        )

    # 100 rag + 40//4 page + 80//4 graph
    assert result["token_stats"]["context_tokens_used"] == 130


def test_empty_graph_context_adds_nothing():
    with _stubbed_db_stats():
        result = _build_result(
            _prepared(page_context="y" * 40, graph_context="", rag_tokens=100),
            raw_answer="an answer",
            response_mode="answer_only",
            source_id=None,
            debug=False,
        )

    assert result["token_stats"]["context_tokens_used"] == 110


def test_graph_tokens_do_not_inflate_savings_ratio():
    """savings_pct compares rag_tokens against the full-DB baseline only —
    adding graph accounting must not move it (see CLAUDE.md token-savings note)."""
    with _stubbed_db_stats(full_content_tokens=500):
        without = _build_result(
            _prepared(graph_context="", rag_tokens=100),
            raw_answer="a", response_mode="answer_only", source_id=None, debug=False,
        )
        with_graph = _build_result(
            _prepared(graph_context="x" * 400, rag_tokens=100),
            raw_answer="a", response_mode="answer_only", source_id=None, debug=False,
        )

    assert without["token_stats"]["savings_pct"] == with_graph["token_stats"]["savings_pct"] == 80
    assert without["token_stats"]["saved_tokens"] == with_graph["token_stats"]["saved_tokens"] == 400


def test_debug_breakdown_reports_graph_tokens():
    with _stubbed_db_stats():
        result = _build_result(
            _prepared(page_context="y" * 40, graph_context="x" * 80, rag_tokens=100),
            raw_answer="an answer",
            response_mode="answer_only",
            source_id=None,
            debug=True,
        )

    breakdown = result["retrieval_path"]["token_breakdown"]
    assert breakdown["vector_tokens"] == 100
    assert breakdown["fts_tokens"] == 10
    assert breakdown["graph_tokens"] == 20


def test_missing_graph_context_key_defaults_to_zero():
    """_build_result must tolerate a prepared dict built before this field existed."""
    prepared = _prepared(page_context="y" * 40, rag_tokens=100)
    del prepared["graph_context"]

    with _stubbed_db_stats():
        result = _build_result(
            prepared,
            raw_answer="an answer",
            response_mode="answer_only",
            source_id=None,
            debug=False,
        )

    assert result["token_stats"]["context_tokens_used"] == 110


# ── _prepare_query ablation flags ─────────────────────────────────────────────

@contextmanager
def _stubbed_retrieval():
    """Stub all three retrieval paths. Yields (search_pages mock, graph backend mock)."""
    backend = MagicMock()
    backend.search_many.return_value = []
    with patch("knowa.retrieval.hybrid._run_vector_search", return_value=([], {})), \
         patch("knowa.retrieval.hybrid.search_pages", return_value=[]) as fts, \
         patch("knowa.retrieval.hybrid.get_graph_backend", return_value=backend), \
         patch("knowa.retrieval.hybrid.get_pages_by_ids", return_value={}):
        yield fts, backend


def test_all_paths_run_by_default():
    with _stubbed_retrieval() as (fts, backend):
        _prepare_query("what is the refund policy", None, None, True, None)

    assert fts.called
    assert backend.search_many.called


def test_use_graph_false_skips_graph_search():
    with _stubbed_retrieval() as (fts, backend):
        _prepare_query("what is the refund policy", None, None, True, None, use_graph=False)

    assert fts.called
    assert not backend.search_many.called


def test_use_fts_false_skips_page_search():
    with _stubbed_retrieval() as (fts, backend):
        _prepare_query("what is the refund policy", None, None, True, None, use_fts=False)

    assert not fts.called
    assert backend.search_many.called


def test_vector_only_arm_skips_both():
    with _stubbed_retrieval() as (fts, backend):
        prepared = _prepare_query(
            "what is the refund policy", None, None, True, None,
            use_fts=False, use_graph=False,
        )

    assert not fts.called
    assert not backend.search_many.called
    assert prepared["page_results"] == []
    assert prepared["graph_results"] == []
    assert prepared["graph_context"] == ""


def test_disabled_graph_omits_entity_relationships_section():
    with _stubbed_retrieval():
        prepared = _prepare_query(
            "what is the refund policy", None, None, True, None, use_graph=False,
        )

    assert "### Entity Relationships" not in prepared["messages"][-1]["content"]


# ── _extract_cited_sources ────────────────────────────────────────────────────

def _sources(*nums):
    return [
        {"num": n, "page_id": f"p{n}", "title": f"Doc {n}",
         "url": None, "source_type": "local"}
        for n in nums
    ]


def test_sources_suffix_on_its_own_line():
    answer, citations = _extract_cited_sources(
        "Tobias Lindqvist leads the Cirrus team.\n\nSources: 5", _sources(1, 5, 9)
    )

    assert answer == "Tobias Lindqvist leads the Cirrus team."
    assert [c["page_id"] for c in citations] == ["p5"]


def test_sources_suffix_appended_to_the_last_sentence():
    """Regression: the pattern required a leading newline, so the model's habit of
    writing '...volume. Sources: 28' left the suffix in the answer text *and* fell
    through to the all-sources fallback, silently disabling citation filtering.
    Observed in every index-arm answer of the 2026-09-05 token-savings bench."""
    answer, citations = _extract_cited_sources(
        "Vantage Freight is the largest Halcyon customer by event volume. Sources: 28",
        _sources(3, 28),
    )

    assert answer == "Vantage Freight is the largest Halcyon customer by event volume."
    assert [c["page_id"] for c in citations] == ["p28"]


def test_sources_suffix_with_markdown_bold():
    answer, citations = _extract_cited_sources(
        "The offsite is in Reykjavik. **Sources:** 4", _sources(4, 7)
    )

    assert answer == "The offsite is in Reykjavik."
    assert [c["page_id"] for c in citations] == ["p4"]


def test_sources_none_yields_no_citations():
    answer, citations = _extract_cited_sources(
        "I do not have enough information. Sources: none", _sources(1, 2)
    )

    assert answer == "I do not have enough information."
    assert citations == []


def test_missing_sources_line_falls_back_to_all_retrieved():
    answer, citations = _extract_cited_sources(
        "Priya Raghunathan is based in Krakow.", _sources(1, 2)
    )

    assert answer == "Priya Raghunathan is based in Krakow."
    assert [c["page_id"] for c in citations] == ["p1", "p2"]


def test_word_ending_in_sources_is_not_treated_as_the_suffix():
    """The relaxed pattern must not fire mid-word — otherwise a sentence ending in
    e.g. 'Datasources: 3' would be truncated and mis-cited."""
    raw = "The pipeline reads from two datasources: 3 feeds and a queue."
    answer, citations = _extract_cited_sources(raw, _sources(1, 3))

    assert answer == raw
    assert [c["page_id"] for c in citations] == ["p1", "p3"]


def test_earlier_sources_mention_does_not_win_over_the_final_line():
    raw = "Sources: disagree on this point.\n\nThe answer is four hours.\n\nSources: 2"
    answer, citations = _extract_cited_sources(raw, _sources(1, 2))

    assert answer == "Sources: disagree on this point.\n\nThe answer is four hours."
    assert [c["page_id"] for c in citations] == ["p2"]


def test_stream_pattern_matches_same_line_suffix():
    """stream_query() holds tokens back once this matches; it has to fire on the
    same-line form too or the suffix streams straight to the caller."""
    assert _SOURCES_PATTERN.search("by event volume. Sources:")
    assert _SOURCES_PATTERN.search("by event volume.\n\nSources:")
    assert not _SOURCES_PATTERN.search("two datasources:")


def test_stream_pattern_does_not_match_at_a_buffer_cut():
    """The streaming buffer holds only the last _TAIL_SIZE chars, so its position 0 is an
    arbitrary cut inside a word. Allowing `^` there truncated
    'reads from two datasources: 3 feeds' at 'data' — the answer lost its tail and the
    rest of the stream was suppressed as if it were a citation list."""
    assert not _SOURCES_PATTERN.search("sources: 3 feeds and a queue.")
    assert not _SOURCES_PATTERN.search("Sources: 3 feeds and a queue.")


def test_stream_holdback_leaves_real_text_intact():
    """Replays the hold-back loop of stream_query() over fixed-size deltas — the loop is
    inline in the generator, so this reproduces it rather than importing it."""
    def simulate(text, size=7):
        out, pending, started = [], "", False
        for i in range(0, len(text), size):
            if started:
                break
            pending += text[i:i + size]
            m = _SOURCES_PATTERN.search(pending)
            if m:
                started = True
                before = pending[:m.start()].rstrip()
                if before:
                    out.append(before)
            elif len(pending) > _TAIL_SIZE:
                out.append(pending[:-_TAIL_SIZE])
                pending = pending[-_TAIL_SIZE:]
        if not started and pending:
            out.append(pending)
        return "".join(out)

    assert simulate(
        "Vantage Freight is the largest Halcyon customer by event volume. Sources: 28"
    ) == "Vantage Freight is the largest Halcyon customer by event volume."
    assert simulate(
        "Tobias Lindqvist leads the Cirrus team.\n\nSources: 5"
    ) == "Tobias Lindqvist leads the Cirrus team."
    assert simulate("Priya Raghunathan is based in Krakow.") == (
        "Priya Raghunathan is based in Krakow."
    )
    assert simulate("The pipeline reads from two datasources: 3 feeds and a queue.") == (
        "The pipeline reads from two datasources: 3 feeds and a queue."
    )


# ── embedder compatibility on the query path ──────────────────────────────────

def test_retrieve_validates_embedder_before_embedding_or_querying():
    from knowa.retrieval import hybrid
    from knowa.storage.index_metadata import EmbedderSpec, EmbeddingMismatchError

    stored = EmbedderSpec("OpenAIEmbedder", "text-embedding-3-small", 1536)
    embedder = MagicMock()
    embedder.model_name = "text-embedding-3-small"
    embedder.dimensions = 512

    with patch.object(hybrid, "get_stored_spec", return_value=stored), \
         patch.object(hybrid, "search_chunks") as search, \
         patch.object(hybrid, "search_pages", return_value=[]):
        try:
            hybrid.retrieve("refund policy", embedder=embedder)
        except EmbeddingMismatchError as exc:
            assert exc.stored == stored
        else:
            raise AssertionError("expected EmbeddingMismatchError")

    embedder.embed.assert_not_called()
    search.assert_not_called()


def test_query_with_default_embedder_is_validated_against_env_settings():
    from knowa.config import settings
    from knowa.retrieval import hybrid
    from knowa.storage.index_metadata import EmbedderSpec, EmbeddingMismatchError

    stored = EmbedderSpec("OpenAIEmbedder", "some-other-model", settings.embedding_dimensions)
    with patch.object(hybrid, "get_stored_spec", return_value=stored), \
         patch.object(hybrid, "embed_query") as embed_query, \
         patch.object(hybrid, "search_pages", return_value=[]), \
         patch.object(hybrid, "get_graph_backend"):
        try:
            hybrid.query("refund policy")
        except EmbeddingMismatchError:
            pass
        else:
            raise AssertionError("expected EmbeddingMismatchError")

    embed_query.assert_not_called()
