# Runbook: How Knowa's graph reaches the AI context

A hands-on walkthrough of the path from raw text to the `### Entity Relationships`
block inside the prompt. Each step is observable in isolation, so when something looks
wrong you can tell *which* stage produced it.

Steps 1 and 2 need no database and no API calls. Steps 3–5 need PostgreSQL. Step 5
makes one embedding call and zero completion calls.

Run every command from the repo root, in a single shell, so the environment overrides
in Step 0 stay in effect.

---

## The path, end to end

| Stage | Code | Output shape |
|---|---|---|
| Extract | `extract_graph()` — `knowa/indexing/graph_extractor.py:86` | `GraphNode` / `GraphEdge` dataclasses |
| Store | `PostgresGraphBackend.upsert()` — `knowa/storage/postgres_graph.py:9` | rows in `graph_nodes` / `graph_edges` |
| Retrieve | `.search_many()` — `knowa/storage/graph_backend.py:28` | flat dicts from a 3-way JOIN |
| Format | `_format_graph()` — `knowa/retrieval/hybrid.py:148` | markdown lines |
| Assemble | `_prepare_query()` — `knowa/retrieval/hybrid.py:164` | `### Entity Relationships` in the user message |

---

## Step 0 — Setup

### Install

```bash
cd /path/to/knowa

pip install -r requirements.txt
python -m spacy download en_core_web_sm
pip install -e .
```

`en_core_web_sm` is required — without it `extract_graph()` returns empty lists and logs
a warning rather than failing, so a missing model looks like "the graph is empty"
instead of an error. `pip install -e .` registers the `knowa` console script.

### Database

Port 5432 on this machine is already occupied by a PostgreSQL that does not accept the
`knowa` credentials. Before starting the container, edit `docker-compose.yml` and change
the host side of the port mapping:

```yaml
ports:
  - "5433:5432"
```

Then:

```bash
docker compose up -d
docker compose ps        # confirm the container is actually up
```

### Environment overrides

`.env` points `DATABASE_URL` at a hosted Render instance, and sets
`ENTITY_LLM_MODEL=gpt-4o-mini`. Override both for this walkthrough — shell variables
take precedence over `.env`, so your file stays untouched:

```bash
export DATABASE_URL=postgresql://knowa:knowa@localhost:5433/knowa
export ENTITY_LLM_MODEL=
```

Blanking `ENTITY_LLM_MODEL` disables the optional LLM entity pass, which keeps Step 3
free and purely spaCy-driven. Turn it back on later if you want to compare entity
quality — it does not change the edges (see [Known issues](#known-issues-this-walkthrough-exposes)).

---

## Step 1 — How the graph is prepared

No database required.

```bash
python - <<'PY'
from knowa.indexing.graph_extractor import extract_graph, is_spacy_available

print("spaCy available:", is_spacy_available())

text = ("Acme Corp signed a contract with Globex in Berlin. "
        "Jane Doe leads the Acme Corp platform team. "
        "Globex reported record revenue in 2024.")

nodes, edges = extract_graph(page_id="demo-page", source_id="demo-src", content=text)

print("\n--- NODES (one per unique entity+type) ---")
for n in nodes:
    print(f"  {n.label:20} {n.entity_type}")

by_id = {n.id: n for n in nodes}
print("\n--- EDGES (co-occurrence within a sentence) ---")
for e in edges:
    print(f"  {by_id[e.source_id].label:20} --{e.relation}--> {by_id[e.target_id].label}")
PY
```

**What to notice.** Nodes are deduplicated by `(text, label_)`, so one row per unique
entity per page. Every edge relation is the literal string `related_to` — the constant
`_COOCCURRENCE_RELATION` at `graph_extractor.py:15`. Edges mean "these two entities
appeared in the same sentence," and nothing stronger.

If `spaCy available: False`, the model download in Step 0 didn't take.

---

## Step 2 — How it becomes markdown

No database required. `_format_graph` is a pure function, so you can feed it rows shaped
exactly like the SQL at `postgres_graph.py:44-53` returns.

```bash
python - <<'PY'
from knowa.retrieval.hybrid import _format_graph

rows = [
    {"label": "Acme Corp", "entity_type": "ORG", "relation": "related_to",
     "target_label": "Globex", "target_type": "ORG", "page_id": "demo-page"},
    {"label": "Acme Corp", "entity_type": "ORG", "relation": "related_to",
     "target_label": "Berlin", "target_type": "GPE", "page_id": "demo-page"},
    {"label": "Jane Doe", "entity_type": "PERSON", "relation": "related_to",
     "target_label": "Acme Corp", "target_type": "ORG", "page_id": "demo-page"},
]

print(_format_graph(rows))
PY
```

**What to notice.** The output is verbatim what lands in the prompt — one line per edge,
in the form `Label (TYPE) -- relation --> Target (TYPE)`.

Two things are worth pausing on:

- The relation is a constant, so `-- related_to -->` costs tokens on every line while
  carrying no information.
- `page_id` is present in the input and dropped from the output. Document chunks and
  full pages get a `[Doc N]` prefix; graph lines get nothing — so the model cannot cite
  anything it learns here, even though the system prompt requires a `Sources:` line.

---

## Step 3 — Index a small corpus

```bash
mkdir -p /tmp/knowa-demo
cat > /tmp/knowa-demo/company.md <<'EOF'
# Acme Corp Overview
Acme Corp signed a partnership with Globex in Berlin in 2024.
Jane Doe leads the Acme Corp platform team.
The platform team maintains the billing service and the search service.
EOF

knowa index /tmp/knowa-demo --name "Graph Demo"
knowa debug
```

`knowa debug` prints node and edge counts plus sample entities. To inspect the rows
directly:

```bash
docker compose exec postgres psql -U knowa -d knowa -c \
  "SELECT label, entity_type, page_id FROM graph_nodes LIMIT 20;"

docker compose exec postgres psql -U knowa -d knowa -c \
  "SELECT relation, COUNT(*) FROM graph_edges GROUP BY relation;"
```

The second query is a quick confirmation of the Step 1 observation: one relation type,
every row.

---

## Step 4 — Retrieval, the stage before formatting

```bash
python - <<'PY'
from knowa.storage.graph_backend import get_graph_backend

be = get_graph_backend()
print("stats:", be.stats())

print("\n--- single-term search ---")
for r in be.search("Acme", limit=5):
    print(" ", r)

print("\n--- search_many, as hybrid.py:179 calls it ---")
for r in be.search_many(["Acme", "Globex", "platform", "billing"], limit=5):
    print(" ", r["label"], "->", r["target_label"])
PY
```

**What to notice.** Compare the two lists. `search_many` (`graph_backend.py:28-54`)
searches *every* term and interleaves the per-term hits round-robin by rank — each term
contributes its best hit before any term contributes its second. So the multi-term list
should show entities drawn from across `Acme`, `Globex`, `platform` and `billing`, not
just the first term.

> **Changed 2026-08-22.** This step previously demonstrated a defect: `search_many`
> called `search()` with the full `limit` per term and broke out as soon as
> `len(results) >= limit`, so the first term that returned 5 rows ended the loop and the
> remaining terms never reached the graph. With `top_k_graph=5` and up to six terms from
> `hybrid.py:179`, five of six terms were typically never searched. The trade-off of the
> fix: the graph path now always issues one query per term (up to six) instead of
> short-circuiting after one.

`search()` matches with `ILIKE '%term%'`, so partial-word hits are expected.
`_extract_search_terms` (`hybrid.py:40`) drops words of 3 characters or fewer before
they reach the graph, which limits the worst of the noise.

---

## Step 5 — The exact text sent to the model

`_prepare_query` runs all three retrieval paths and builds the message list. Printing it
makes one embedding call and no completion call, so you see the assembled prompt without
paying for an answer.

```bash
python - <<'PY'
from knowa.retrieval.hybrid import _prepare_query

prepared = _prepare_query(
    question="What does Jane Doe work on at Acme Corp?",
    history=None,
    source_id=None,
    use_index=True,
    raw_context=None,
)

print("=== SYSTEM ===")
print(prepared["messages"][0]["content"])
print("\n=== USER (this is the assembled context) ===")
print(prepared["messages"][-1]["content"])
PY
```

**What to notice.** Find the `### Entity Relationships` heading. That is your Step 2
markdown, sitting inside the `## Context` block alongside `### Document Chunks` and
`### Full Pages`. The assembly happens at `hybrid.py:219-226`, and each of the three
sections is included only if its retrieval path returned something.

The same view through the CLI:

```bash
knowa chat --debug "What does Jane Doe work on at Acme Corp?"
```

`--debug` includes `retrieval_path.graph_triples`, which is the Step 4 output — the
input to Step 2's formatting.

---

## Troubleshooting

| Symptom | Where to look |
|---|---|
| `### Entity Relationships` missing from Step 5 | Step 4 first. An empty graph result omits the section entirely — no term matched any entity. |
| Graph section present but irrelevant | Step 4. `search()` matches on `ILIKE '%term%'`, so a short or common term can pull in unrelated entities. |
| Zero nodes after `knowa index` | Step 1. `is_spacy_available()` returning `False` means the model is missing — extraction returns empty rather than erroring. |
| `knowa: command not found` | `pip install -e .` from Step 0. |
| Connection refused / auth failure | The `DATABASE_URL` export in Step 0, and the 5433 port remap. |
| Model answers without citing graph facts | Expected. Graph lines carry no `[Doc N]`, so nothing there is citable. |

---

## Known issues this walkthrough exposes

These are current behaviors in the code, not setup mistakes. Step 2 is where you see
them.

**Every edge has the same relation.** `_COOCCURRENCE_RELATION` is the relation at both
`GraphEdge(` construction sites — `graph_extractor.py:124` (spaCy) and `:186` (the LLM
pass). Enabling `ENTITY_LLM_MODEL` improves the entities but still wires every pair with
`related_to`, so the triple format carries no relational information either way.

**Graph facts are uncitable.** `search()` returns `n.page_id`
(`postgres_graph.py:45`), `_format_graph` discards it. Graph page IDs also never enter
`all_page_ids` or `_build_numbered_sources` (`hybrid.py:76`, `:185-190`), so adding a
`[Doc N]` prefix requires those call sites to change too — the formatter alone cannot
fix it.

---

**Fixed 2026-08-22, previously listed here:**

- *Only one search term reaches the graph* — see the note in Step 4.
- *Graph tokens are uncounted* — `context_tokens_used` now sums
  `rag_tokens + page_context_tokens + graph_context_tokens`, and `--debug`'s
  `token_breakdown` gained a `graph_tokens` field. `savings_pct` deliberately still
  compares `rag_tokens` alone against the full-DB baseline, so that figure is unchanged.

---

## Cleanup

```bash
knowa clear /tmp/knowa-demo
rm -rf /tmp/knowa-demo
docker compose down
```
