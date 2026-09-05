# Runbook — token savings, with Knowa vs without

Measures how many context tokens a query costs when retrieval selects the context, against
stuffing every document into the prompt. This is the "does the index pay for itself" number.

**What it measures:** context tokens per query, per arm, plus the reduction between them.
**What it does not:** answer quality. Answers print side by side so you can eyeball whether
the index arm lost anything, but nothing scores them — that is what
`scripts/run_ablation.py` is for. See CLAUDE.md → "Vector-vs-graph ablation".

## Prerequisites

1. **Postgres up and holding the corpus.** `knowa list` should show the source with a
   non-zero page and chunk count.
2. **`OPENAI_API_KEY` resolving to the key you think it is.** A real exported env var beats
   `.env` in pydantic-settings, silently. Check with:
   ```bash
   python -c "from knowa.config import settings; k=settings.openai_api_key; print(k[:8]+'...'+k[-4:])"
   ```
   If that disagrees with `.env`, `unset OPENAI_API_KEY` in the shell. See CLAUDE.md →
   "Environment variables" for why this bites.
3. **A working vector index.** Confirm retrieval is not truncating before trusting any token
   figure — a starved index returns less context and would read as *better* savings:
   ```bash
   TOP_K_CHUNKS=5 python scripts/diagnose_retrieval.py --source "Ablation Corpus"
   ```
   Every question should report `children=` equal to `top_k_chunks`. See
   `docs/diagnose-runbook.md`.

## Input file

`scripts/bench_token_savings.json` — 12 questions reused from `scripts/ablation_questions.json`,
so every answer is known to exist in the corpus.

**The corpus itself is not in the repo** — it is generated, and gitignored. Both the `source`
and `no_index_dir` below refer to something you must create first:

```bash
python scripts/make_ablation_corpus.py --out ./ablation_corpus --distractors 200
knowa index ./ablation_corpus --name "Ablation Corpus"
```

The generator is seeded and byte-for-byte reproducible, so everyone gets the same 224 files.
`knowa bench` fails with a clear message (`no_index_dir '...' is not a directory`) if you skip
this, rather than a traceback.

```json
{
  "source": "Ablation Corpus",
  "no_index_dir": "./ablation_corpus",
  "questions": ["...", "..."]
}
```

- `source` — label or source_id, resolved via `resolve_source_id()`. Scopes the index arm.
- `no_index_dir` — directory concatenated into the prompt for the no-index arm.
- Omit `no_index_dir` and only the index arm runs, which defeats the purpose.

Note `_load_dir_as_context` caps the no-index arm at **100,000 tokens** (`cli.py:492`) and
prints a truncation warning if it hits that. The ablation corpus (224 files) loads as ~42,000
tokens and sends 41,867 per query, so it fits whole. A larger corpus will truncate, and the
comparison stops being apples-to-apples.

## Run it

```bash
# what retrieval could cost
TOP_K_CHUNKS=5 knowa bench scripts/bench_token_savings.json

# what it costs today — .env sets TOP_K_CHUNKS=50
knowa bench scripts/bench_token_savings.json
```

Run both. The gap between them is the answer to whether `TOP_K_CHUNKS=50` is costing
anything: at 224 pages it pulls 50 of 224 child chunks per query instead of 5. The first
number is the potential, the second is production.

## Reading the output

Per question, two blocks — `[with index]` and `[no index]` — each ending in a bracketed
`[tokens · time]` line, followed by both answers in full.

The summary block reports:

```
  Context tokens per query
    with index:         7,321 avg  (min 7,001 · max 7,537)
    without index:     41,867 avg  (min 41,867 · max 41,867)

    34,546 fewer tokens per query with the index (82.5% reduction, 6x smaller)
    across 12 question(s): 414,549 tokens saved in total
```

(Those are the real 2026-09-05 figures, not an illustration — see "Measured runs" below.)

The no-index arm is flat across questions by construction — it always sends everything.

**Two token figures appear in the same output and are not the same thing.** Each
`[with index]` line carries its own `savings_pct`, which compares only vector-retrieved
parent chunks against all parent-chunk tokens in the DB. The summary compares what was
actually sent to the model in each arm. Different denominators. Don't quote them
interchangeably — in the 2026-09-05 run the per-question `savings_pct` read **77-78%** while
the summary reduction read **82.5%**, close enough to be mistaken for each other.

## Measured runs

### Production arm — `.env` `TOP_K_CHUNKS=50`, 2026-09-05

`knowa bench scripts/bench_token_savings.json`, 224-file ablation corpus, source
`Ablation Corpus`. Recorded under the assumption this was the plain command with `.env`'s
`TOP_K_CHUNKS=50` — no override was shown, and ~7.3k context tokens is roughly 2.4x what
five child chunks would produce.

| | with index | no index |
|---|---|---|
| Context tokens / query | 7,321 avg (7,001-7,537) | 41,867 (flat) |
| Reduction | 34,546 fewer / query — 82.5%, 6x smaller | — |
| Total across 12 questions | 414,549 tokens saved | — |
| Latency | 1.1s avg (0.8-1.6s) | 1.1s avg (0.7-1.4s) |

Latency is a wash. The index neither pays for itself nor costs anything in wall time here;
the whole case is the token reduction.

**Quality cost — read this before the 82.5%.** The bench questions are
`scripts/ablation_questions.json` in order, so they carry its A/B/C categories: Q1-Q5 are
Category A (fact buried in an off-topic doc), Q6-Q8 Category B (two-hop bridge), Q9-Q12
Category C (obvious-document controls).

| Category | Index arm | No-index arm |
|---|---|---|
| A (Q1-Q5) | 5/5 | 5/5 |
| B (Q6-Q8) | **1/3** — Q7 only | 3/3 |
| C (Q9-Q12) | 4/4 | 4/4 |

- **All four C controls pass.** That is the breakage detector CLAUDE.md relies on, and run 3's
  failure mode (controls at 0.00, empty context) is gone. It says the instrument works; it
  does not validate the token figure — see the caveat below.
- **The Q3/Q6 pair is the sharpest evidence in the run.** Q3 "Who leads the Cirrus team?" →
  "Tobias Lindqvist." Q6 "Which city is the lead of the Cirrus team based in?" → the index
  arm knows the lead but not the city; the no-index arm gets Tallinn out of the relocations
  document. First hop retrieves, second does not. That is the structural two-hop limit
  CLAUDE.md predicts (`search()` returns only edges touching a matched entity) surfacing as a
  measured answer failure, not a scoring artifact. Q8 (Osaka → Halcyon) fails the same way —
  the index arm reports Osaka is not mentioned at all.
- **Citations were broken, and this run is what exposed it — since fixed, so a re-run will
  not look like this.** Every index-arm answer that cited anything left the raw suffix in the
  answer text: `Sources: 28`, `Sources: 5`, `Sources: 30`, `Sources: 1`. `_extract_cited_sources`
  only matched a `Sources:` preceded by a newline, and the model appends it to the last
  sentence instead. The invisible half was worse than the cosmetic one: the parser fell into
  its "LLM ignored the instruction" branch and returned *every* retrieved source as a
  citation — up to ~60 at `top_k_chunks=50` — so citation filtering was failing open on every
  query. Fixed 2026-09-05 in `hybrid.py` (`_SOURCES_PREFIX`, 10 regression tests in
  `tests/unit/test_retrieval.py`). Separate from the known "graph facts are uncitable" issue,
  which is still open. Token figures above are unaffected — the parse happens after synthesis.

**Second caveat: the two arms are not counted with the same instrument.** The index arm's
`rag_tokens` is a real tiktoken sum from the DB's `token_count` column, while the FTS and
graph blocks, and the entire no-index arm, are `len(text) // 4` character estimates
(`hybrid.py` `_build_result`, `cli.py:516`). char/4 is a reasonable English approximation but
the error does not cancel across a comparison, so treat 82.5% as accurate to a few points,
not to the decimal. Deliberately not changed before the `TOP_K_CHUNKS=5` arm runs — swapping
the tokenizer mid-experiment would make the two arms non-comparable. Recorded under CLAUDE.md
→ Known issues.

**Caveat on the 82.5%: prerequisite 3 is now complete (2026-09-05).** The
`diagnose_retrieval.py` confirmation had been interrupted on 2026-09-04; it has now run:

```bash
TOP_K_CHUNKS=50 python scripts/diagnose_retrieval.py --source "Ablation Corpus"
```

**Result: `children=50 parents=50` on all 12 questions, 12 distinct page sets, mean coverage
22.3%.** Vector search returns a full `top_k`, so the 82.5% is not a truncation artifact.
Passing C controls could never have established this on their own — at `TOP_K_CHUNKS=50` over
224 pages an index returning 30 chunks instead of 50 would still answer every C question
correctly *and* report better savings.

One thing this still does **not** close: the numerator and denominator are measured with
different instruments (`rag_tokens` from tiktoken vs the no-index arm's `len(raw_context) // 4`),
noted below and deliberately unchanged until the `TOP_K_CHUNKS=5` arm runs. So 82.5% is now
free of the truncation doubt but is still an approximation, not a validated figure.

The script's own verdict — "borderline at 22% coverage, results will be noisy" — is a
statement about the *corpus*, not the index, and is the thing to address before run 4 (more
distractors; the script notes that lowering `top_k_chunks` is the weaker fix).

### Potential arm — `TOP_K_CHUNKS=5`

**Not yet run.** Without it the doc's central question — what `TOP_K_CHUNKS=50` actually
costs — has no answer, since there is nothing to subtract the production arm from. Do not
extrapolate it from the numbers above.

```bash
TOP_K_CHUNKS=5 knowa bench scripts/bench_token_savings.json
```

Worth watching when it runs: whether Category A survives the drop from 50 chunks to 5. B is
already failing at 50 and has no room to fall further.

## Cost

The no-index arm sends the full corpus every question: 41,867 input tokens × 12 ≈ **502,000**
per run, plus the index arm's ~88,000 and 24 completions on whatever `OPENAI_MODEL` is set to.
Two runs doubles it. Trim the questions list to sample — the per-query token math holds at any
count.

## What to watch for

- **Index arm refusing questions the no-index arm answers.** That is the tradeoff becoming
  visible, and it matters more than the token number. Stop and look at which questions.
- **Suspiciously good savings.** Check `children=` from the diagnostic first. A truncating
  index produces excellent savings and terrible answers.
- **`savings_pct` reading 0%** on a small corpus is expected when retrieval fetches most of
  it — that is the `TOP_K_CHUNKS=50` effect, not a bug.
