"""Unit tests for GraphBackend.search_many — no DB, no spaCy model, no API calls.

Exercises the default search_many() implementation on the ABC via a stub backend
that records every search() call.
"""
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

# graph_backend imports graph_extractor, which imports spacy at module level. Import the
# real package if it is installed, and only fall back to a stub if it genuinely is not.
#
# Do NOT use `if "spacy" not in sys.modules` here. That condition is true whenever spacy
# has merely not been imported yet, so it installs a MagicMock even on machines where the
# real package is present — and because this file sorts before test_graph_extractor.py,
# that mock would be what those tests import, silently yielding zero entities.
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
    from knowa.storage.graph_backend import GraphBackend


class StubBackend(GraphBackend):
    """Returns a canned hit list per term and records the terms it was asked for."""

    def __init__(self, hits_by_term: dict[str, list[dict]]):
        self._hits = hits_by_term
        self.searched: list[str] = []

    def search(self, query, limit=5, source_id=None):
        self.searched.append(query)
        return self._hits.get(query, [])[:limit]

    # Unused abstract members — search_many() only needs search().
    def upsert(self, nodes, edges): ...
    def delete_for_page(self, page_id): ...
    def clear_for_source(self, source_id): ...
    def clear_all(self): ...
    def stats(self): return {"node_count": 0, "edge_count": 0}
    def sample_entities(self, limit=15): return []


def _row(label, target):
    return {
        "label": label,
        "entity_type": "ORG",
        "relation": "related_to",
        "target_label": target,
        "target_type": "ORG",
        "page_id": "p1",
    }


def _hits(label, n):
    return [_row(label, f"{label}-target-{i}") for i in range(n)]


# ── every term is searched ────────────────────────────────────────────────────

def test_all_terms_are_searched_even_when_first_fills_limit():
    """Regression: the old implementation broke out of the loop as soon as the
    first term filled the limit, so later terms never reached the graph."""
    backend = StubBackend({
        "Acme": _hits("Acme", 5),
        "Globex": _hits("Globex", 5),
        "platform": _hits("platform", 5),
    })

    backend.search_many(["Acme", "Globex", "platform"], limit=5)

    assert backend.searched == ["Acme", "Globex", "platform"]


def test_results_are_spread_across_terms():
    """A single high-yield term must not consume the whole limit."""
    backend = StubBackend({
        "Acme": _hits("Acme", 5),
        "Globex": _hits("Globex", 5),
        "platform": _hits("platform", 5),
    })

    results = backend.search_many(["Acme", "Globex", "platform"], limit=3)

    assert [r["label"] for r in results] == ["Acme", "Globex", "platform"]


def test_round_robin_takes_best_hit_of_each_term_first():
    backend = StubBackend({"A": _hits("A", 3), "B": _hits("B", 3)})

    results = backend.search_many(["A", "B"], limit=4)

    # Rank 0 of each term, then rank 1 of each term.
    assert [(r["label"], r["target_label"]) for r in results] == [
        ("A", "A-target-0"),
        ("B", "B-target-0"),
        ("A", "A-target-1"),
        ("B", "B-target-1"),
    ]


# ── limit and dedup behaviour ─────────────────────────────────────────────────

def test_never_exceeds_limit():
    backend = StubBackend({t: _hits(t, 5) for t in ["a", "b", "c", "d", "e", "f"]})

    results = backend.search_many(["a", "b", "c", "d", "e", "f"], limit=5)

    assert len(results) == 5


def test_duplicate_edges_across_terms_collapse():
    shared = _row("Acme", "Globex")
    backend = StubBackend({"Acme": [shared], "Globex": [shared]})

    results = backend.search_many(["Acme", "Globex"], limit=5)

    assert len(results) == 1


def test_terms_with_no_hits_are_skipped_without_shrinking_results():
    backend = StubBackend({"Acme": _hits("Acme", 3), "nomatch": []})

    results = backend.search_many(["nomatch", "Acme"], limit=3)

    assert len(results) == 3
    assert {r["label"] for r in results} == {"Acme"}


def test_fewer_hits_than_limit_returns_what_exists():
    backend = StubBackend({"Acme": _hits("Acme", 2)})

    results = backend.search_many(["Acme"], limit=5)

    assert len(results) == 2


# ── degenerate inputs ─────────────────────────────────────────────────────────

def test_empty_terms_returns_empty_and_issues_no_search():
    backend = StubBackend({})

    assert backend.search_many([], limit=5) == []
    assert backend.searched == []


def test_zero_limit_returns_empty_and_issues_no_search():
    backend = StubBackend({"Acme": _hits("Acme", 5)})

    assert backend.search_many(["Acme"], limit=0) == []
    assert backend.searched == []


def test_source_id_is_forwarded_to_every_search():
    captured = []

    class Recording(StubBackend):
        def search(self, query, limit=5, source_id=None):
            captured.append(source_id)
            return super().search(query, limit=limit, source_id=source_id)

    backend = Recording({"a": _hits("a", 1), "b": _hits("b", 1)})
    backend.search_many(["a", "b"], limit=5, source_id="src-1")

    assert captured == ["src-1", "src-1"]
