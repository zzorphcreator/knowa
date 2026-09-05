#!/usr/bin/env python3
"""Pre-flight check for the ablation. Zero LLM calls.

Prints the exact ### Entity Relationships block each question would receive, and
whether the target fact is actually in it.

Why this matters: settings.top_k_graph (default 5) truncates the graph block, and
PostgresGraphBackend.search() has no ORDER BY — so for a bridge entity appearing in
many documents, the five rows that come back are arbitrary. If a Category-A target
is not in the block, the ablation would be measuring truncation, not the hypothesis,
and a 0.00 on that category would be uninterpretable.

Read the output like this:

    target_in_block=True   the question is a fair test
    target_in_block=False  the answer was never in the prompt — widen TOP_K_GRAPH
    empty block            no edge exists — spaCy did not extract the entity at all,
                           which is an extraction problem, not a retrieval one

If targets are missing, widen the block and re-run this script:

    TOP_K_GRAPH=25 python scripts/preflight_ablation.py --source "Ablation Corpus"

Then run the ablation at whatever value made the targets appear, and report that
value — a graph needing 25 rows to land the fact is itself a finding about cost.

Usage:
    python scripts/preflight_ablation.py --source "Ablation Corpus"
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="source label or id to scope to")
    ap.add_argument("--questions", default=str(Path(__file__).parent / "ablation_questions.json"))
    ap.add_argument("--include-c", action="store_true",
                    help="also show control questions (graph is not expected to matter)")
    args = ap.parse_args()

    from knowa.config import settings
    from knowa.retrieval.hybrid import _extract_search_terms, _format_graph
    from knowa.storage.graph_backend import get_graph_backend

    source_id = None
    if args.source:
        from knowa.storage.sync_store import resolve_source_id
        source_id = resolve_source_id(args.source)
        if source_id is None:
            print(f"No indexed source found for '{args.source}'. Try: knowa list", file=sys.stderr)
            return 1

    spec = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    backend = get_graph_backend()

    stats = backend.stats()
    print(f"graph: {stats.get('node_count', '?')} nodes, {stats.get('edge_count', '?')} edges")
    print(f"TOP_K_GRAPH = {settings.top_k_graph}")
    print(f"source      = {args.source or '(all sources)'}")
    print()

    missing: list[str] = []
    empty: list[str] = []

    for q in spec["questions"]:
        if q["category"] == "C" and not args.include_c:
            continue

        terms = _extract_search_terms(q["question"])[:6]
        rows = backend.search_many(terms, settings.top_k_graph, source_id)
        block = _format_graph(rows)
        targets = [form for fact in q["facts"] for form in fact]
        found = any(t.lower() in block.lower() for t in targets)

        if not rows:
            empty.append(q["id"])
        elif not found:
            missing.append(q["id"])

        flag = "ok  " if found else ("EMPTY" if not rows else "MISS")
        print(f"{flag} {q['id']} [{q['category']}]  target_in_block={found}  rows={len(rows)}")
        print(f"       terms: {terms}")
        for line in block.splitlines():
            print(f"       | {line}")
        if not block:
            print("       | (no graph rows returned)")
        print()

    # ── verdict ──────────────────────────────────────────────────────────────
    print("─" * 78)
    cat_a_missing = [i for i in missing + empty if i.startswith("A")]
    if empty:
        print(f"EMPTY blocks for: {', '.join(empty)}")
        print("  No edges matched. Check that spaCy extracted the bridge entity at all:")
        print("    knowa debug")
        print("  Invented proper nouns and diacritics (Kraków) are the usual culprits.")
    if missing:
        print(f"Target not in block for: {', '.join(missing)}")
        print(f"  Truncation at TOP_K_GRAPH={settings.top_k_graph}. Retry wider:")
        print("    TOP_K_GRAPH=25 python scripts/preflight_ablation.py --source ...")
    if cat_a_missing:
        print()
        print(f"Category A is NOT yet interpretable: {', '.join(sorted(cat_a_missing))}")
        print("  A zero on these would measure truncation or extraction, not the graph.")
    elif not missing and not empty:
        print("All checked targets are present in their graph block.")
        print("Category A is a fair test. Safe to run the ablation.")

    print()
    print("Note: Category B targets are EXPECTED to be missing — those facts are two hops")
    print("away and search() returns only edges touching a matched entity. That is the")
    print("limit being measured, not a setup problem.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
