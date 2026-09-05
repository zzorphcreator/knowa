#!/usr/bin/env python3
"""Vector-only vs vector+graph ablation.

Runs each question through the retrieval arms below and scores the answers against
a per-question fact checklist, so the result is a number rather than an impression.

Arms:
    vector        use_fts=False, use_graph=False   — dense retrieval alone
    vector+graph  use_fts=False, use_graph=True    — the graph's isolated contribution
    default       use_fts=True,  use_graph=True    — what production actually runs

The first two are the A/B the experiment is about. "default" is included because it
is the configuration the production decision is actually about; drop it with
--no-default if you only want the clean two-arm comparison.

Scoring is a fact checklist: each question declares the facts a correct answer must
contain, each fact as a list of accepted surface forms. This deliberately scores the
ANSWER TEXT, not citations — graph lines carry no [Doc N] prefix, so any
citation-based metric would under-credit the graph arm for a known, unrelated reason.

Usage:
    python scripts/make_ablation_corpus.py --out ./ablation_corpus
    knowa index ./ablation_corpus --name "Ablation Corpus"
    python scripts/run_ablation.py --source "Ablation Corpus"

    python scripts/run_ablation.py --source "Ablation Corpus" --repeats 3
    python scripts/run_ablation.py --source "Ablation Corpus" --out results.json
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ARMS: list[tuple[str, bool, bool]] = [
    # (name, use_fts, use_graph)
    ("vector", False, False),
    ("vector+graph", False, True),
    ("default", True, True),
]


# A refusal that quotes the question's own terms would otherwise score as correct:
# "the context does not contain the four hours SLA" matches the fact form "four hours".
# Substring matching cannot see negation, so refusals are detected and zeroed instead.
_REFUSALS = (
    "does not mention", "does not state", "does not say", "does not contain",
    "does not identify", "does not specify", "does not provide",
    "doesn't mention", "doesn't state", "doesn't say", "doesn't contain",
    "not enough information", "no information", "cannot determine", "can't determine",
    "cannot be determined", "unable to determine", "i don't have", "i do not have",
    "no context", "not provided in the context", "isn't in the provided context",
)


def is_refusal(answer: str) -> bool:
    return any(p in answer.lower() for p in _REFUSALS)


def score_answer(answer: str, facts: list[list[str]]) -> tuple[int, list[bool]]:
    """Fact checklist. A fact scores if an accepted surface form appears BEFORE any
    refusal phrase.

    Position matters, not mere presence. Two real cases from the runs:

      "...does not contain the Halcyon SLA for severity-one issues"
          refusal first  -> "four hours" must not score

      "Payroll runs through Solvent Bank. The context does not specify non-euro..."
          fact first     -> "Solvent Bank" must still score

    A flat is_refusal() check gets the second case wrong, so compare offsets.
    """
    low = answer.lower()
    refusal_at = min((low.find(p) for p in _REFUSALS if p in low), default=len(low) + 1)

    hits: list[bool] = []
    for fact in facts:
        positions = [low.find(f.lower()) for f in fact if f.lower() in low]
        hits.append(bool(positions) and min(positions) < refusal_at)
    return sum(hits), hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="source label or id to scope retrieval to")
    ap.add_argument("--questions", default=str(Path(__file__).parent / "ablation_questions.json"))
    ap.add_argument("--repeats", type=int, default=1,
                    help="runs per question per arm; >1 averages over LLM nondeterminism")
    ap.add_argument("--no-default", action="store_true", help="run only the two clean arms")
    ap.add_argument("--out", help="write full results as JSON to this path")
    ap.add_argument("--only", help="comma-separated question ids or categories (e.g. A,C or A1,B2)")
    ap.add_argument("--force", action="store_true",
                    help="run even if the coverage pre-check says the result is uninterpretable")
    args = ap.parse_args()

    spec = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    questions = spec["questions"]

    if args.only:
        wanted = {t.strip().upper() for t in args.only.split(",")}
        questions = [q for q in questions
                     if q["id"].upper() in wanted or q["category"].upper() in wanted]
        if not questions:
            print(f"No questions matched --only {args.only}", file=sys.stderr)
            return 1

    arms = [a for a in ARMS if not (args.no_default and a[0] == "default")]

    from knowa.retrieval.hybrid import query

    source_id = None
    if args.source:
        from knowa.storage.sync_store import resolve_source_id
        source_id = resolve_source_id(args.source)
        if source_id is None:
            print(f"No indexed source found for '{args.source}'. Try: knowa list", file=sys.stderr)
            return 1

    # ── coverage pre-check ───────────────────────────────────────────────────
    # If top_k_chunks is large relative to the corpus, retrieval returns everything and
    # every arm sees every fact. The run then scores 1.00 everywhere and means nothing.
    # This is cheap to check and expensive to discover after 36 LLM calls.
    from knowa.config import settings

    if source_id:
        from knowa.storage.page_store import get_page_ids_by_source
        page_count = len(get_page_ids_by_source(source_id))
        if page_count and settings.top_k_chunks >= page_count * 0.5:
            print("=" * 78)
            print("REFUSING TO RUN — retrieval would not be selective.")
            print()
            print(f"  top_k_chunks = {settings.top_k_chunks}, corpus = {page_count} pages")
            print(f"  Vector search would return up to {min(settings.top_k_chunks, page_count)} "
                  f"of {page_count} pages for every question,")
            print("  so every arm sees every fact and all arms score 1.00 regardless.")
            print()
            print("  Fix — set top_k_chunks below the corpus size for this run:")
            print(f"      TOP_K_CHUNKS=5 python {' '.join(sys.argv)}")
            print()
            print("  Verify first with:")
            print(f"      TOP_K_CHUNKS=5 python scripts/diagnose_retrieval.py "
                  f"--source \"{args.source}\"")
            print()
            print("  Override with --force if you know what you are doing.")
            print("=" * 78)
            if not args.force:
                return 2
            print("\n--force given; continuing anyway.\n")

    total_calls = len(questions) * len(arms) * args.repeats
    print(f"{len(questions)} question(s) x {len(arms)} arm(s) x {args.repeats} repeat(s) "
          f"= {total_calls} LLM calls")
    print(f"Source: {args.source or '(all sources)'}   top_k_chunks={settings.top_k_chunks}\n")

    results: list[dict] = []
    SEP = "─" * 78

    for q in questions:
        print(SEP)
        print(f"{q['id']} [{q['category']}]  {q['question']}")
        print(f"     fact lives in: {q['fact_location']}")
        print()

        for arm_name, use_fts, use_graph in arms:
            scores, ctx_tokens, graph_tokens, latencies, answers = [], [], [], [], []

            for _ in range(args.repeats):
                t0 = time.monotonic()
                try:
                    r = query(
                        q["question"],
                        response_mode="answer_only",
                        source_id=source_id,
                        debug=True,
                        use_fts=use_fts,
                        use_graph=use_graph,
                    )
                except Exception as exc:
                    print(f"  {arm_name:14} ERROR: {exc}")
                    break
                latencies.append(time.monotonic() - t0)
                answer = r["answer"]
                answers.append(answer)
                hit, _ = score_answer(answer, q["facts"])
                scores.append(hit / len(q["facts"]))
                stats = r.get("token_stats", {})
                ctx_tokens.append(stats.get("context_tokens_used", 0))
                breakdown = r.get("retrieval_path", {}).get("token_breakdown", {})
                graph_tokens.append(breakdown.get("graph_tokens", 0))
            else:
                mean_score = statistics.mean(scores)
                mean_ctx = statistics.mean(ctx_tokens)
                mean_graph = statistics.mean(graph_tokens)
                mark = "PASS" if mean_score == 1.0 else ("part" if mean_score > 0 else "MISS")
                print(f"  {arm_name:14} {mark}  score {mean_score:.2f}  "
                      f"ctx {mean_ctx:>6,.0f} tok  graph {mean_graph:>4,.0f} tok  "
                      f"{statistics.mean(latencies):.1f}s")
                preview = answers[0].replace("\n", " ")
                print(f"                 {preview[:150]}")
                results.append({
                    "id": q["id"], "category": q["category"], "arm": arm_name,
                    "score": mean_score, "context_tokens": mean_ctx,
                    "graph_tokens": mean_graph,
                    "latency_s": statistics.mean(latencies),
                    "answers": answers,
                })
        print()

    # ── aggregate ────────────────────────────────────────────────────────────
    print(SEP)
    print("SUMMARY\n")
    categories = sorted({r["category"] for r in results})
    arm_names = [a[0] for a in arms]

    header = f"{'':10}" + "".join(f"{a:>22}" for a in arm_names)
    print(header)
    for cat in categories:
        row = f"{'cat ' + cat:10}"
        for arm in arm_names:
            rs = [r for r in results if r["category"] == cat and r["arm"] == arm]
            if not rs:
                row += f"{'—':>22}"
                continue
            s = statistics.mean(r["score"] for r in rs)
            t = statistics.mean(r["context_tokens"] for r in rs)
            row += f"{f'{s:.2f}  ({t:,.0f} tok)':>22}"
        print(row)

    row = f"{'ALL':10}"
    for arm in arm_names:
        rs = [r for r in results if r["arm"] == arm]
        s = statistics.mean(r["score"] for r in rs)
        t = statistics.mean(r["context_tokens"] for r in rs)
        row += f"{f'{s:.2f}  ({t:,.0f} tok)':>22}"
    print(row)

    # ── the headline: quality delta vs token cost ────────────────────────────
    def arm_mean(arm, key, cat=None):
        rs = [r for r in results if r["arm"] == arm and (cat is None or r["category"] == cat)]
        return statistics.mean(r[key] for r in rs) if rs else 0.0

    if "vector" in arm_names and "vector+graph" in arm_names:
        print()
        d_score = arm_mean("vector+graph", "score") - arm_mean("vector", "score")
        d_tok = arm_mean("vector+graph", "context_tokens") - arm_mean("vector", "context_tokens")
        print(f"vector+graph vs vector:  score {d_score:+.2f}   tokens {d_tok:+,.0f}/query")
        for cat in categories:
            ds = arm_mean("vector+graph", "score", cat) - arm_mean("vector", "score", cat)
            dt = arm_mean("vector+graph", "context_tokens", cat) - arm_mean("vector", "context_tokens", cat)
            print(f"  cat {cat}: score {ds:+.2f}   tokens {dt:+,.0f}/query")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nFull results written to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
