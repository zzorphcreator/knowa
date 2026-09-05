# RESOLVED 2026-09-04 — root cause was the ivfflat index

Confirmed by running `diagnose_retrieval.py` against a verified-healthy corpus
(224 pages / 224 parents / 224 children, all present, no dropped parents).

`children=` per question came back `1, 5, 0, 1, 5, 1, 5, 4, 2, 5, 2, 4` against
`top_k_chunks=5`. `search_chunks` is a bare `ORDER BY embedding <=> %s LIMIT 5` with no
similarity threshold (`chunk_store.py:46-55`), over 224 rows that all match the filter — a
sequential scan cannot return fewer than 5. **The vector index is silently truncating
results, and sometimes returning nothing at all.**

Two compounding defects:

1. **Zero-vector pollution.** `pipeline.py:50` stores `[0.0] * dim` for every parent chunk,
   and `001_initial.sql:41-43` indexes `embedding` with no partial predicate. The ivfflat
   index holds 448 vectors, 224 of them identical zeros, while `search_chunks` only ever
   wants children. Cosine distance to a zero vector is undefined, so those rows sort
   unpredictably. With `lists = 100` that is ~4.5 vectors per list, roughly half of them
   parents that get filtered out after the probe.
2. **The index is built on an empty table.** `run_migrations()` runs at every startup
   (`db.py:81`, via `cli.py:145` and API startup) and executes `CREATE INDEX IF NOT EXISTS
   … USING ivfflat`. On a fresh database that fires before any rows exist, so the k-means
   centroids are computed over nothing. pgvector's own guidance is to build an ivfflat
   index *after* loading data; built empty, recall is degraded permanently.

Effect in production: **every Knowa query silently retrieves fewer chunks than configured,
sometimes zero, with no error and nothing in the logs.** The model then says "not enough
information" and looks like a retrieval-quality problem.

## Fix options

- Immediate, for corpora this size: drop the index. At 224 rows exact search is instant.
  `DROP INDEX idx_chunks_embedding;`
- Make it partial so parents stay out: `CREATE INDEX … USING ivfflat (embedding
  vector_cosine_ops) WHERE chunk_type = 'child'`, and stop writing zero vectors for parents.
- Rebuild after indexing rather than at migration time, with `lists` sized to the row count.
- Or move to HNSW (pgvector ≥ 0.5), which has no probe-truncation failure mode.

## Consequence for the ablation

Run 3's "directional signal" — Category A scoring 0.00 / 0.00 / 0.40, read as *FTS is doing
the work and the graph adds nothing* — **is invalid and must not be carried forward.** The
vector arm was crippled by index truncation, so FTS only looked strong by comparison. Every
arm that included vector search was measuring a broken index. Re-run after fixing the index
before drawing any conclusion about FTS or the graph.

---

# Runbook — settle the run-3 "empty context" question

One command, zero LLM completions (one embedding call per question, fractions of a cent). It decides
whether run 3's empty context was a **production bug** or a **broken index**. Nothing else
about the ablation should be touched until this prints.

Written from reading the source at commit `fdec8a7` + working tree, not from a verified run.

---

## Step 0 — preconditions

```bash
docker compose up -d
```

`docker-compose.yml:9` still publishes `"5432:5432"`. If you remap to 5433 as usual, edit it
before `up` and make sure `DATABASE_URL` in `.env` agrees. Mismatch here fails loudly
(connection refused), so it won't be confused with the thing you're measuring.

`OPENAI_API_KEY` must be set — `_run_vector_search` embeds each question. No completions.

## Step 1 — confirm the source label

```bash
knowa list
```

`--source` goes through `resolve_source_id()` (`sync_store.py:65`), which tries `label`
first and then falls back to a raw `source_id`. The 224-doc corpus lives in
`ablation_corpus/`. If the LABEL column doesn't literally say `Ablation Corpus`, use
whatever it does say — or copy the SOURCE_ID column verbatim. Don't retype the path from
memory: `LocalDirectoryConnector` stores the resolved absolute path, and a trailing slash
or an unresolved symlink won't match.

Note the PAGES and CHUNKS columns now — you'll want them in step 3.

## Step 2 — SQL first (zero OpenAI calls)

`diagnose_retrieval.py` needs one embedding call per question. If OpenAI is unavailable
(expired credits, wrong org), the same question is answerable in pure SQL — and better,
because these scan the whole corpus instead of a `top_k` sample.

Get `<id>` from the SOURCE_ID column in step 1.

```sql
-- (1) do both chunk types exist at all?
SELECT chunk_type, COUNT(*) FROM chunks GROUP BY chunk_type;

-- (2) pages with NO chunks  → branch (b)
SELECT COUNT(*) FROM pages p
WHERE p.source_id = '<id>'
  AND NOT EXISTS (SELECT 1 FROM chunks c WHERE c.page_id = p.id);

-- (3) children whose parent_id does not resolve  → branch (a)
SELECT COUNT(*) FROM chunks c
JOIN pages pg ON pg.id = c.page_id
WHERE pg.source_id = '<id>'
  AND c.chunk_type = 'child'
  AND c.parent_id IS NOT NULL
  AND NOT EXISTS (SELECT 1 FROM chunks p WHERE p.id = c.parent_id);
```

Query (2) **must** be scoped to `source_id`. Unscoped it counts Notion container pages,
which legitimately index with 0 chunks.

Query (3) is meaningful because `parent_id` is a bare `TEXT` column with no foreign key
(`001_initial.sql:31`) — only `page_id` has one. Orphans are structurally possible.

**Predicted result, given the mechanism in the next section: (3) returns 0 and (2) returns
> 0.** If (3) comes back non-zero there is a *second* mechanism nobody has explained, and
that is a bigger finding than the one this runbook was written for.

## Step 2b — run the diagnostic (needs OpenAI)

```bash
TOP_K_CHUNKS=5 python scripts/diagnose_retrieval.py --source "Ablation Corpus"
```

The env prefix matters: `.env` sets `TOP_K_CHUNKS=50`, and an inline env var outranks the
`.env` file in pydantic-settings. Without it you re-run the ceiling that invalidated run 1.

**If step 3 lands on branch (c) — clean, nothing dropped — run it once more without the
prefix:**

```bash
python scripts/diagnose_retrieval.py --source "Ablation Corpus"
```

`top_k_chunks` changes how many children come back, not whether their parents resolve. At 5
you might get five children that all happen to resolve while a partial-parent problem sits
just outside the window; at 50 the DROPPED counter samples ten times as much of the corpus.
Still zero completions. A clean branch (c) isn't trustworthy until this second run also
comes back clean.

## Step 3 — read the output

Header first:

```
corpus            : N parent-chunk tokens across 224 pages
top_k_chunks      : 5
```

`top_k_chunks` must print **5**. If it prints 50 the override didn't take and the rest of
the output is meaningless.

Then one block per question:

```
A3   children= 5 parents= 5    3,912 tok  =   2.1% of corpus
     pages: ...
```

### Branch (a) — real production bug

```
A3   children= 5 parents= 5        0 tok  =   0.0% of corpus  ** 5 child(ren) DROPPED — parent chunk not found **
```

`** N DROPPED **` means vector search returned children whose `parent_id` doesn't resolve
in the `chunks` table. `_format_chunks` (`hybrid.py:107-112`) drops exactly these behind
`if parent:` — silently, no error, no log. That's the empty context, and it's a live bug on
every query path in production, not an ablation artifact.

The trailing WARNING block prints the confirming SQL:

```sql
SELECT chunk_type, COUNT(*) FROM chunks GROUP BY chunk_type;
```

Healthy: `parent` and `child` both non-zero, child > parent. A re-index over a
partially-cleared source is the usual way the parents go missing.

### Branch (b) — indexing failed

```
A3   children= 0 parents= 0        0 tok  =   0.0% of corpus
```

`children=0` means `search_chunks` found nothing to return — there are `pages` rows with no
`chunks` rows. Cross-check the header: CLAUDE.md's ~30,000-token expectation is an estimate,
so look for an order-of-magnitude shortfall, not a small deviation. Also compare against the
CHUNKS column from step 1.

**This is a code defect, not a setup problem — CLAUDE.md's "Setup, not code" line is wrong.**
`_index_page` (`pipeline.py:29-32`) does three things in three separate transactions:

1. `upsert_page(page)` — commits
2. `delete_chunks_for_page(page.id)` — commits
3. `chunk_page` → embed → `upsert_chunks` — **can throw**

Every `get_conn()` is its own transaction, so by the time the embedding call at
`pipeline.py:43`/`:46` raises, the page row is committed and its chunks are already gone.
Nothing puts them back. The callers then swallow the exception per page
(`pipeline.py:116-118`, `:150-151`, `:177-178`), increment `stats["errors"]`, and carry on —
so the run completes and reports success with a non-zero error count that is easy to miss.

Any OpenAI failure during indexing — expired credits, a 429, a network blip — therefore
manufactures exactly this state, page by page, for as long as the failure lasts.

**Ordering trap:** re-indexing while OpenAI is still failing *reproduces the bug rather than
fixing it*, and destroys the evidence. Confirm OpenAI works first, then re-index:

```bash
knowa clear ./ablation_corpus --yes
knowa index ./ablation_corpus --name "Ablation Corpus" --workers 4
```

Then re-run step 2 before anything else.

### Branch (c) — neither, retrieval is healthy

No `** DROPPED **`, `children=5` throughout, varying token counts and page sets. Then the
empty context was neither of the two candidates and the cause is still open — say so rather
than picking one. Read the VERDICT line for the coverage question, which is separate:

- `< ~15%` — selective, the ablation can measure something
- `> ~40%` — ceiling effect again
- "every question retrieved the SAME set of pages" — retrieval isn't discriminating

## One trap in the VERDICT line

If **every** row shows `children=0`, the page-set collapse check (`len(page_sets) == 1`)
sees 12 identical empty sets and prints *"every question retrieved the SAME set of pages…
Any ablation on this corpus measures nothing."* That reads like the run-1 ceiling and is the
opposite failure. **Ignore the VERDICT whenever `children=0`** — branch (b) governs.

## What this does not settle

Controls C1/C3 scoring 0.00 across all arms is the other run-3 defect. If branch (a) or (b)
is confirmed and fixed, the controls are the thing to re-check next — they may or may not
have had the same cause.
