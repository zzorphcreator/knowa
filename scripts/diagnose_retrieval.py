#!/usr/bin/env python3
"""Is retrieval actually selective? Zero LLM calls (one embedding call per question).

An ablation only measures something if retrieval must CHOOSE. If top_k_chunks pulls
most of the corpus into context, every arm sees every fact, every arm scores 1.00, and
the comparison is meaningless — including questions designed to be unanswerable.

This prints, per question, which pages vector retrieval actually returned and what
fraction of the corpus that represents.

Read the output like this:

    coverage < ~15%   retrieval is selective; the ablation can measure something
    coverage > ~40%   ceiling effect; grow the corpus or lower top_k_chunks
    identical token
    counts per row    retrieval is returning the same context regardless of question,
                      which is the strongest possible sign of a ceiling

Usage:
    python scripts/diagnose_retrieval.py --source "Ablation Corpus"
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="source label or id")
    ap.add_argument("--questions", default=str(Path(__file__).parent / "ablation_questions.json"))
    args = ap.parse_args()

    from knowa.config import settings
    from knowa.retrieval.hybrid import _run_vector_search
    from knowa.storage.chunk_store import get_token_stats
    from knowa.storage.page_store import get_page_ids_by_source

    source_id = None
    if args.source:
        from knowa.storage.sync_store import resolve_source_id
        source_id = resolve_source_id(args.source)
        if source_id is None:
            print(f"No indexed source found for '{args.source}'. Try: knowa list", file=sys.stderr)
            return 1

    db_stats = get_token_stats(source_id)
    corpus_tokens = int(db_stats.get("full_content_tokens") or 0)

    page_count = len(get_page_ids_by_source(source_id)) if source_id else -1

    print(f"corpus            : {corpus_tokens:,} parent-chunk tokens"
          f"{f' across {page_count} pages' if page_count >= 0 else ''}")
    print(f"top_k_chunks      : {settings.top_k_chunks}")
    print(f"parent_chunk_size : {settings.parent_chunk_size}")
    print()

    spec = json.loads(Path(args.questions).read_text(encoding="utf-8"))

    from knowa.storage.page_store import get_pages_by_ids

    rows = []
    for q in spec["questions"]:
        child_results, parents = _run_vector_search(q["question"], source_id)
        seen, tokens = [], 0
        for r in child_results:
            pid = r.get("parent_id")
            if pid and pid not in seen:
                seen.append(pid)
                tokens += (parents.get(pid) or {}).get("token_count") or 0

        # _format_chunks silently drops any child whose parent cannot be resolved, which
        # empties the context without erroring. Count that explicitly.
        with_parent = [r for r in child_results if r.get("parent_id")]
        orphan = [r for r in child_results if not r.get("parent_id")]
        unresolved = [r for r in with_parent if r["parent_id"] not in parents]

        page_ids = list(dict.fromkeys(r["page_id"] for r in child_results if r.get("page_id")))
        titles = get_pages_by_ids(page_ids)
        names = sorted((titles.get(p) or {}).get("title", p[:8]) for p in page_ids)

        pct = (tokens / corpus_tokens * 100) if corpus_tokens else 0
        rows.append((q["id"], len(child_results), len(seen), tokens, pct, tuple(names),
                     len(unresolved), len(orphan)))
        warn = ""
        if unresolved:
            warn = f"  ** {len(unresolved)} child(ren) DROPPED — parent chunk not found **"
        elif orphan:
            warn = f"  ({len(orphan)} child(ren) have no parent_id)"
        print(f"{q['id']:4} children={len(child_results):2} parents={len(seen):2}  "
              f"{tokens:>7,} tok  = {pct:5.1f}% of corpus{warn}")
        print(f"     pages: {', '.join(names)}")

    print()
    token_counts = {r[3] for r in rows}
    page_sets = {r[5] for r in rows}
    mean_pct = sum(r[4] for r in rows) / len(rows) if rows else 0
    print(f"mean coverage    : {mean_pct:.1f}% of corpus per query")
    print(f"distinct page sets: {len(page_sets)} across {len(rows)} questions")

    dropped = sum(r[6] for r in rows)
    if dropped:
        print()
        print(f"WARNING: {dropped} retrieved child chunk(s) were dropped across all questions")
        print("  because their parent chunk could not be found. _format_chunks discards these")
        print("  silently (hybrid.py:107-112), so context shrinks or empties with no error.")
        print("  Check that parent chunks were written for every page:")
        print("    SELECT chunk_type, COUNT(*) FROM chunks GROUP BY chunk_type;")
        print("  A re-index over a partially-cleared source is the usual cause.")

    print()
    if len(page_sets) == 1:
        print("VERDICT: every question retrieved the SAME set of pages.")
        print("  Retrieval is not discriminating between questions at all. Any ablation")
        print("  on this corpus measures nothing — every arm sees every fact.")
        if page_count > 0 and settings.top_k_chunks >= page_count * 0.5:
            print()
            print(f"  CAUSE: top_k_chunks={settings.top_k_chunks} vs {page_count} pages.")
            print("  Vector search is asked for more chunks than the corpus contains, so it")
            print("  returns all of them. This is a config mismatch, NOT a corpus-size")
            print("  problem — check whether TOP_K_CHUNKS is set in .env. Retry with:")
            print("      TOP_K_CHUNKS=5 python scripts/diagnose_retrieval.py --source ...")
    elif len(token_counts) == 1:
        print("VERDICT: identical token counts but differing page sets — check the")
        print("  parent token_count values; _format_chunks may be over-counting.")
    elif mean_pct > 40:
        print(f"VERDICT: retrieval sees {mean_pct:.0f}% of the corpus per query — ceiling effect.")
        print("  Facts the graph is supposed to surface are already in context via chunks.")
    elif mean_pct > 15:
        print(f"VERDICT: borderline at {mean_pct:.0f}% coverage. Results will be noisy.")
    else:
        print(f"VERDICT: {mean_pct:.0f}% coverage — retrieval is selective. Ablation is valid.")

    print()
    print("To fix a ceiling: grow the corpus (more distractor documents) so the target")
    print("pages must be found rather than included by default. Lowering top_k_chunks")
    print("is the weaker fix — it shrinks context without making retrieval harder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
