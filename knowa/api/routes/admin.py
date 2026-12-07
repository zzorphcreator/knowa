import logging
from collections import defaultdict
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from knowa.config import settings
from knowa.api.middleware.auth import require_api_key
from knowa.connectors.confluence import ConfluenceConnector
from knowa.connectors.local import LocalDirectoryConnector
from knowa.connectors.notion import NotionConnector
from knowa.indexing.pipeline import run_full_rebuild, run_incremental_sync, run_single_page
from knowa.storage.chunk_store import get_token_stats
from knowa.storage.db import get_conn
from knowa.storage.index_metadata import EmbeddingMismatchError, check_compatible, embedder_spec
from knowa.storage.page_store import list_pages_by_source

router = APIRouter()
logger = logging.getLogger(__name__)


class RebuildResponse(BaseModel):
    status: str
    message: str


class IndexLocalDirRequest(BaseModel):
    directory: str


def _get_sources():
    sources = []
    if settings.notion_api_key:
        sources.append(NotionConnector(api_key=settings.notion_api_key))
    if all([
        settings.confluence_base_url,
        settings.confluence_username,
        settings.confluence_api_token,
        settings.confluence_space_key,
    ]):
        sources.append(ConfluenceConnector(
            base_url=settings.confluence_base_url,
            username=settings.confluence_username,
            api_token=settings.confluence_api_token,
            space_key=settings.confluence_space_key,
        ))
    if not sources:
        raise HTTPException(status_code=503, detail="No wiki sources configured.")
    return sources


def _guard_embedder(full: bool = False, confirm: bool = False) -> None:
    """409 if the .env embedder differs from the one the index was built with.

    Only a full rebuild may switch embedders, and only with confirm=true: it clears
    every source's vectors, not just the one being rebuilt.
    """
    try:
        check_compatible(embedder_spec())
    except EmbeddingMismatchError as exc:
        if full and confirm:
            logger.warning("Confirmed embedder switch via full rebuild:\n%s", exc)
            return
        hint = (
            "\n\nThis full rebuild would switch embedders: all stored vectors are cleared "
            "and every source re-embeds on its next sync. Re-send with confirm=true to proceed."
            if full else ""
        )
        raise HTTPException(status_code=409, detail=str(exc) + hint)


def _run_rebuild(
    full: bool = False,
    source_type: str | None = None,
    source_id: str | None = None,
):
    sources = []
    want_notion     = not source_type or source_type == "notion"
    want_confluence = not source_type or source_type == "confluence"
    want_local      = not source_type or source_type == "local"

    # Explicit single local directory rebuild
    if source_type == "local" and source_id:
        try:
            sources = [LocalDirectoryConnector(source_id)]
        except ValueError as exc:
            logger.error("Local rebuild failed to init: %s", exc)
            return
    else:
        if want_notion and settings.notion_api_key:
            sources.append(NotionConnector(api_key=settings.notion_api_key))
        if want_confluence and all([
            settings.confluence_base_url,
            settings.confluence_username,
            settings.confluence_api_token,
            settings.confluence_space_key,
        ]):
            sources.append(ConfluenceConnector(
                base_url=settings.confluence_base_url,
                username=settings.confluence_username,
                api_token=settings.confluence_api_token,
                space_key=settings.confluence_space_key,
            ))
        if want_local:
            from knowa.storage.db import get_conn
            with get_conn() as conn:
                with conn.cursor() as cur:
                    if source_id:
                        cur.execute(
                            "SELECT source_id FROM sync_state WHERE source_type='local' AND source_id=%s",
                            (source_id,),
                        )
                    else:
                        cur.execute("SELECT source_id FROM sync_state WHERE source_type='local'")
                    local_ids = [row[0] for row in cur.fetchall()]
            for lid in local_ids:
                try:
                    sources.append(LocalDirectoryConnector(lid))
                except ValueError as exc:
                    logger.error("Skipping local source %s: %s", lid, exc)

    if not sources:
        logger.warning("No matching sources to rebuild (source_type=%s, source_id=%s)", source_type, source_id)
        return
    for source in sources:
        try:
            stats = run_full_rebuild(source) if full else run_incremental_sync(source)
            logger.info("Rebuild complete for %s: %s", source.source_id, stats)
        except Exception as exc:
            logger.error("Rebuild failed for %s: %s", source.source_id, exc)


@router.post("/admin/index-page", response_model=RebuildResponse)
async def index_single_page(
    page_id: str,
    background_tasks: BackgroundTasks,
    _: str = Depends(require_api_key),
) -> RebuildResponse:
    """Index a single Notion page by ID without affecting sync state."""
    _guard_embedder()

    def _run(pid: str):
        sources = _get_sources()
        for source in sources:
            try:
                stats = run_single_page(source, pid)
                logger.info("Single-page index complete for %s: %s", pid, stats)
            except Exception as exc:
                logger.error("Single-page index failed for %s: %s", pid, exc)

    background_tasks.add_task(_run, page_id)
    return RebuildResponse(
        status="accepted",
        message=f"Background indexing started for page {page_id}.",
    )


@router.post("/admin/index-local-dir", response_model=RebuildResponse)
async def index_local_dir(
    request: IndexLocalDirRequest,
    background_tasks: BackgroundTasks,
    full: bool = False,
    confirm: bool = False,
    _: str = Depends(require_api_key),
) -> RebuildResponse:
    """Index all documents in a local directory recursively.

    A full index that switches embedders also needs ?confirm=true.
    """
    try:
        source = LocalDirectoryConnector(request.directory)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _guard_embedder(full, confirm)

    def _run(src: LocalDirectoryConnector, do_full: bool):
        try:
            stats = run_full_rebuild(src) if do_full else run_incremental_sync(src)
            logger.info("Local index complete for %s: %s", src.source_id, stats)
        except Exception as exc:
            logger.error("Local index failed for %s: %s", src.source_id, exc)

    background_tasks.add_task(_run, source, full)
    mode = "full rebuild" if full else "incremental sync"
    return RebuildResponse(
        status="accepted",
        message=f"Background {mode} started for {request.directory}.",
    )


@router.post("/admin/rebuild", response_model=RebuildResponse)
async def trigger_rebuild(
    background_tasks: BackgroundTasks,
    full: bool = False,
    source_type: str | None = None,
    source_id: str | None = None,
    confirm: bool = False,
    _: str = Depends(require_api_key),
) -> RebuildResponse:
    """
    Trigger an on-demand rebuild in the background.
    Pass ?full=true to force a complete re-index.
    Pass ?source_type=notion|confluence|local to limit to one source type.
    Pass ?source_id=<path> together with source_type=local to target a specific local directory.
    Pass ?confirm=true with full=true to switch embedders (returns 409 without it).
    """
    _guard_embedder(full, confirm)
    background_tasks.add_task(_run_rebuild, full=full, source_type=source_type, source_id=source_id)
    mode = "full rebuild" if full else "incremental sync"
    scope = f" for {source_type or source_id}" if (source_type or source_id) else " for all sources"
    return RebuildResponse(status="accepted", message=f"Background {mode} started{scope}.")


@router.get("/admin/sources", tags=["Admin"])
async def get_sources_status(_: str = Depends(require_api_key)) -> dict:
    """Return all indexed sources from sync_state with live page/chunk counts."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    ss.source_id,
                    ss.source_type,
                    ss.label,
                    ss.last_synced_at,
                    COUNT(DISTINCT p.id)  AS page_count,
                    COUNT(DISTINCT c.id)  AS chunk_count
                FROM sync_state ss
                LEFT JOIN pages  p ON p.source_id = ss.source_id
                LEFT JOIN chunks c ON c.page_id = p.id AND c.chunk_type = 'child'
                GROUP BY ss.source_id, ss.source_type, ss.label, ss.last_synced_at
                ORDER BY ss.source_type, ss.label
            """)
            cols = [d[0] for d in cur.description]
            rows = []
            for row in cur.fetchall():
                r = dict(zip(cols, row))
                if r.get("last_synced_at"):
                    r["last_synced_at"] = r["last_synced_at"].isoformat()
                rows.append(r)
    return {
        "sources": rows,
        "configured": {
            "notion": bool(settings.notion_api_key),
            "confluence": bool(all([
                settings.confluence_base_url,
                settings.confluence_username,
                settings.confluence_api_token,
                settings.confluence_space_key,
            ])),
        },
    }


@router.get("/admin/graph", tags=["Admin"])
async def get_graph_data(
    source_id: str | None = None,
    search: str | None = None,
    limit: int = 200,
    _: str = Depends(require_api_key),
) -> dict:
    """
    Return aggregated graph data for visualization.
    graph_nodes stores one row per entity per page; this endpoint collapses them
    to logical nodes by (lower(label), entity_type) and maps edges accordingly.
    """
    if settings.graph_backend.lower() != "postgres":
        raise HTTPException(
            status_code=501,
            detail=(
                f"Graph tab requires GRAPH_BACKEND=postgres. "
                f"Current backend: {settings.graph_backend}. "
                f"Update your .env and restart the server, then run a Full Rebuild."
            ),
        )

    import hashlib
    limit = min(max(limit, 10), 500)

    def make_lid(canonical_label: str, entity_type: str) -> str:
        return hashlib.md5(f"{canonical_label}|{entity_type}".encode()).hexdigest()[:16]

    from knowa.indexing.graph_extractor import is_spacy_available
    spacy_ok = is_spacy_available()

    with get_conn() as conn:
        with conn.cursor() as cur:
            # Total physical node count (with optional source filter via pages join)
            if source_id:
                cur.execute(
                    "SELECT COUNT(*) FROM graph_nodes gn "
                    "JOIN pages p ON p.id = gn.page_id WHERE p.source_id = %s",
                    [source_id],
                )
            else:
                cur.execute("SELECT COUNT(*) FROM graph_nodes")
            total_physical = cur.fetchone()[0]

            # Total page count (to distinguish "DB empty" from "no entities in docs")
            if source_id:
                cur.execute("SELECT COUNT(*) FROM pages WHERE source_id = %s", [source_id])
            else:
                cur.execute("SELECT COUNT(*) FROM pages")
            total_pages = cur.fetchone()[0]

            # Build WHERE clause for logical node aggregation
            node_filters: list[str] = []
            node_params: list = []
            node_join = ""
            if source_id:
                node_join = "JOIN pages p ON p.id = gn.page_id"
                node_filters.append("p.source_id = %s")
                node_params.append(source_id)
            if search:
                node_filters.append("LOWER(gn.label) LIKE %s")
                node_params.append(f"%{search.lower()}%")
            node_where = ("WHERE " + " AND ".join(node_filters)) if node_filters else ""

            cur.execute(f"""
                WITH node_edge_counts AS (
                    SELECT node_id, SUM(cnt) AS total FROM (
                        SELECT source_id AS node_id, COUNT(*) AS cnt
                          FROM graph_edges GROUP BY source_id
                        UNION ALL
                        SELECT target_id AS node_id, COUNT(*) AS cnt
                          FROM graph_edges GROUP BY target_id
                    ) t GROUP BY node_id
                )
                SELECT
                    LOWER(gn.label)               AS canonical_label,
                    gn.entity_type,
                    MAX(gn.label)                 AS display_label,
                    COUNT(DISTINCT gn.id)         AS page_count,
                    COALESCE(SUM(nec.total), 0)::int AS edge_count,
                    ARRAY_AGG(gn.id)              AS physical_ids
                FROM graph_nodes gn
                {node_join}
                LEFT JOIN node_edge_counts nec ON nec.node_id = gn.id
                {node_where}
                GROUP BY LOWER(gn.label), gn.entity_type
                ORDER BY edge_count DESC, page_count DESC
                LIMIT %s
            """, node_params + [limit])

            rows = cur.fetchall()
            if not rows:
                return {
                    "nodes": [],
                    "edges": [],
                    "total_physical_nodes": total_physical,
                    "total_graph_edges": 0,
                    "total_pages": total_pages,
                    "spacy_available": spacy_ok,
                }

            nodes: list[dict] = []
            physical_to_lid: dict[str, str] = {}
            all_physical_ids: list[str] = []

            for row in rows:
                canonical_label, entity_type, display_label, page_count, edge_count, physical_ids = row
                lid = make_lid(canonical_label, entity_type or "")
                nodes.append({
                    "id": lid,
                    "label": display_label,
                    "entity_type": entity_type or "OTHER",
                    "page_count": int(page_count),
                    "edge_count": int(edge_count),
                })
                for pid in physical_ids:
                    physical_to_lid[pid] = lid
                    all_physical_ids.append(pid)

            # Fetch edges where both endpoints are in our node set
            cur.execute("""
                SELECT source_id, target_id, COUNT(*) AS weight
                FROM graph_edges
                WHERE source_id = ANY(%s) AND target_id = ANY(%s)
                GROUP BY source_id, target_id
            """, [all_physical_ids, all_physical_ids])
            edge_rows = cur.fetchall()

            cur.execute("SELECT COUNT(*) FROM graph_edges")
            total_graph_edges = cur.fetchone()[0]

    # Collapse physical edges → logical edges (undirected, deduplicated by min/max)
    logical_edges: dict[tuple[str, str], int] = {}
    for src_pid, tgt_pid, weight in edge_rows:
        lid_a = physical_to_lid.get(src_pid)
        lid_b = physical_to_lid.get(tgt_pid)
        if not lid_a or not lid_b or lid_a == lid_b:
            continue
        key = (min(lid_a, lid_b), max(lid_a, lid_b))
        logical_edges[key] = logical_edges.get(key, 0) + int(weight)

    edges = [
        {"from": k[0], "to": k[1], "weight": v}
        for k, v in sorted(logical_edges.items(), key=lambda x: -x[1])
    ]

    return {
        "nodes": nodes,
        "edges": edges,
        "total_physical_nodes": total_physical,
        "total_graph_edges": total_graph_edges,
        "total_pages": total_pages,
        "spacy_available": spacy_ok,
    }


@router.get("/admin/browse", tags=["Admin"])
async def browse_directory(path: str = "/", _: str = Depends(require_api_key)) -> dict:
    """Return subdirectories of `path` for the directory picker UI."""
    from pathlib import Path as _Path
    target = _Path(path).resolve()
    if not target.is_dir():
        raise HTTPException(status_code=400, detail="Not a directory")
    dirs = []
    try:
        for entry in target.iterdir():
            try:
                if entry.is_dir() and not entry.name.startswith("."):
                    dirs.append(str(entry))
            except OSError:
                continue
        dirs.sort()
    except OSError:
        pass
    parent = str(target.parent) if target != target.parent else None
    return {"path": str(target), "parent": parent, "dirs": dirs}


@router.get("/admin/stats", tags=["Admin"])
async def get_stats(_: str = Depends(require_api_key)) -> dict:
    """Return token efficiency stats for the index."""
    stats = get_token_stats()
    embedded = int(stats.get("embedded_tokens") or 0)    # child chunks only
    parent = int(stats.get("full_content_tokens") or 0)  # parent chunks (not embedded)
    naive = embedded + parent                             # what naive (embed all) would cost
    saved = parent                                        # parent tokens we didn't embed
    savings_pct = round(saved / naive * 100) if naive else 0
    cost_per_m = 0.02  # text-embedding-3-small $/1M tokens
    return {
        "embedded_tokens": embedded,
        "naive_tokens": naive,
        "saved_tokens": saved,
        "savings_pct": savings_pct,
        "child_chunks": int(stats.get("child_chunks") or 0),
        "parent_chunks": int(stats.get("parent_chunks") or 0),
        "total_pages": int(stats.get("total_pages") or 0),
        "embedding_cost_actual": round(embedded / 1_000_000 * cost_per_m, 6),
        "embedding_cost_naive": round(naive / 1_000_000 * cost_per_m, 6),
        "embedding_dimensions": settings.embedding_dimensions,
    }


@router.get("/admin/pages", tags=["Admin"])
async def get_indexed_pages(_: str = Depends(require_api_key)) -> dict:
    """Return all indexed pages grouped by source type with chunk counts."""
    pages = list_pages_by_source()
    grouped: dict = defaultdict(list)
    for page in pages:
        grouped[page["source_type"]].append(page)
    return dict(grouped)


@router.get("/admin/file", include_in_schema=False)
async def serve_local_file(
    path: str = Query(..., description="Absolute file path"),
    key: str = Query("", description="API key (query param for browser-tab navigation)"),
) -> FileResponse:
    """Serve an indexed local file through the HTTP layer so browsers can open it."""
    if key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid API key.")

    file_path = Path(path).resolve()
    file_uri = file_path.as_uri()  # file:///abs/path/to/file

    # Security: only serve files that are present in the index as local pages.
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM pages WHERE url = %s AND source_type = 'local' LIMIT 1",
                (file_uri,),
            )
            if not cur.fetchone():
                raise HTTPException(status_code=403, detail="File is not an indexed local source.")

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    return FileResponse(path=str(file_path))


@router.get("/admin/ui", response_class=HTMLResponse, include_in_schema=False)
async def admin_ui() -> HTMLResponse:
    """Serve the admin dashboard with the API key embedded from server config."""
    import json
    html = _ADMIN_HTML.replace("'__API_KEY__'", json.dumps(settings.api_key))
    return HTMLResponse(
        content=html,
        headers={"Cache-Control": "no-store"},
    )


_ADMIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Knowa</title>
<script>
function switchTab(name) {
  document.getElementById('tab-ask').style.display   = name === 'ask'   ? 'block' : 'none';
  document.getElementById('tab-admin').style.display = name === 'admin' ? 'block' : 'none';
  document.getElementById('tab-graph').style.display = name === 'graph' ? 'flex'  : 'none';
  document.querySelectorAll('.tab-btn').forEach(function(btn, i) {
    btn.classList.toggle('active', ['ask','admin','graph'][i] === name);
  });
  if (name === 'ask' && typeof loadAskSources === 'function') loadAskSources();
  if (name === 'admin') {
    if (typeof loadStats === 'function') loadStats();
    if (typeof loadSources === 'function') loadSources();
    if (typeof loadPages === 'function') loadPages();
  }
  if (name === 'graph' && typeof populateGraphSourceFilter === 'function') {
    populateGraphSourceFilter();
  }
}
document.addEventListener('DOMContentLoaded', function() {
  ['ask', 'admin', 'graph'].forEach(function(name, i) {
    var btns = document.querySelectorAll('.tab-btn');
    if (btns[i]) btns[i].addEventListener('click', function() { switchTab(name); });
  });
});
</script>
<script defer src="https://cdn.tailwindcss.com"></script>
<script defer src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
<style>
  body { font-family: 'Inter', system-ui, sans-serif; }
  .toast { animation: slideIn 0.2s ease; }
  @keyframes slideIn { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:translateY(0); } }
  .source-notion     { background:#f1f5f9; color:#334155; border:1px solid #cbd5e1; }
  .source-confluence { background:#f1f5f9; color:#334155; border:1px solid #cbd5e1; }
  .source-local      { background:#f1f5f9; color:#334155; border:1px solid #cbd5e1; }
  .source-default    { background:#f1f5f9; color:#334155; border:1px solid #cbd5e1; }
  tr:hover td { background:#f8fafc; }
  .tab-btn { transition: all .15s; }
  .tab-btn.active { border-bottom: 2px solid #334155; color: #0f172a; font-weight:600; }
  .tab-btn:not(.active) { border-bottom: 2px solid transparent; color: #64748b; }
  #answerText { white-space: pre-wrap; line-height: 1.7; }
  .spinner { border:2px solid #e2e8f0; border-top-color:#475569; border-radius:50%; width:16px; height:16px; animation:spin .6s linear infinite; display:inline-block; }
  .btn { border:1px solid #cbd5e1; background:#fff; color:#374151; border-radius:0.5rem; font-size:.75rem; font-weight:500; padding:.375rem .75rem; cursor:pointer; transition:background .15s; }
  .btn:hover { background:#f8fafc; }
  .btn:disabled { opacity:.5; cursor:default; }
  @keyframes spin { to { transform: rotate(360deg); } }
  details[open] .details-chevron { transform: rotate(180deg); }
  .details-chevron { transition: transform .2s ease; }
</style>
</head>
<body class="bg-slate-50 min-h-screen">

<!-- Header -->
<header class="bg-white border-b border-slate-200 px-6 py-3 flex items-center shadow-sm">
  <div class="flex items-center gap-3">
    <span class="text-lg font-semibold text-slate-800">Knowa</span>
  </div>
</header>

<!-- Tab nav -->
<nav class="bg-white border-b border-slate-200 px-6 flex gap-6">
  <button class="tab-btn active py-3 text-sm">Ask</button>
  <button class="tab-btn py-3 text-sm">Index &amp; Admin</button>
  <button class="tab-btn py-3 text-sm">Graph</button>
</nav>

<!-- ═══════════════ ASK TAB ═══════════════ -->
<div id="tab-ask" style="display:block" class="max-w-3xl mx-auto px-6 py-8">

  <div class="bg-white rounded-xl border border-slate-200 shadow-sm p-6">
    <h2 class="text-base font-semibold text-slate-800 mb-4">Ask a question</h2>

    <textarea id="questionInput" rows="3" placeholder="What would you like to know?"
      class="w-full text-sm border border-slate-300 rounded-lg px-4 py-3 resize-none focus:outline-none focus:ring-1 focus:ring-slate-400 mb-3"
      onkeydown="if(event.key==='Enter'&&(event.ctrlKey||event.metaKey))askQuestion()"></textarea>

    <div class="flex items-center justify-between">
      <div class="flex items-center gap-2">
        <label class="text-xs text-slate-500">Mode</label>
        <select id="responseMode"
          class="text-xs border border-slate-300 rounded-lg px-2 py-1.5 focus:outline-none focus:ring-1 focus:ring-slate-400">
          <option value="with_citations">With citations</option>
          <option value="answer_only">Answer only</option>
          <option value="full">Full (chunks + citations)</option>
        </select>
        <label class="text-xs text-slate-500 ml-2">Source</label>
        <select id="askSourceFilter"
          class="text-xs border border-slate-300 rounded-lg px-2 py-1.5 focus:outline-none focus:ring-1 focus:ring-slate-400">
          <option value="">All sources</option>
        </select>
      </div>
      <div class="flex items-center gap-3">
        <span class="text-xs text-slate-400">Ctrl+Enter to submit</span>
        <button id="askBtn" onclick="askQuestion()"
          class="btn text-sm px-5 py-2">
          Ask
        </button>
      </div>
    </div>
  </div>

  <!-- Token savings badge (B) -->
  <div id="tokenBadge" class="hidden mt-4 bg-slate-50 border border-slate-200 rounded-xl px-5 py-4">
    <p class="text-xs font-semibold text-slate-500 uppercase tracking-wide mb-2">Query token savings</p>
    <div class="grid grid-cols-3 gap-4 text-center">
      <div>
        <p class="text-lg font-bold text-slate-700" id="badgeUsed">—</p>
        <p class="text-xs text-slate-500 mt-0.5">Tokens used</p>
      </div>
      <div>
        <p class="text-lg font-bold text-slate-700" id="badgeFull">—</p>
        <p class="text-xs text-slate-500 mt-0.5">Without index</p>
      </div>
      <div>
        <p class="text-2xl font-bold text-slate-700" id="badgePct">—</p>
        <p class="text-xs text-slate-500 mt-0.5">Saved</p>
      </div>
    </div>
  </div>

  <!-- Answer -->
  <div id="answerCard" class="hidden mt-4 space-y-4">

    <div class="bg-white rounded-xl border border-slate-200 shadow-sm p-6">
      <div class="flex items-center gap-2 mb-3">
        <span class="text-xs font-semibold text-slate-400 uppercase tracking-wide">Answer</span>
      </div>
      <p id="answerText" class="text-slate-800 text-sm leading-relaxed"></p>
    </div>

    <!-- Citations -->
    <div id="citationsCard" class="hidden bg-white rounded-xl border border-slate-200 shadow-sm p-6">
      <p class="text-xs font-semibold text-slate-500 uppercase tracking-wide mb-3">Sources</p>
      <ul id="citationsList" class="space-y-2"></ul>
    </div>

    <!-- Chunks -->
    <div id="chunksCard" class="hidden bg-white rounded-xl border border-slate-200 shadow-sm p-6">
      <p class="text-xs font-semibold text-slate-500 uppercase tracking-wide mb-3">Retrieved chunks</p>
      <div id="chunksList" class="space-y-3"></div>
    </div>

  </div>

  <div id="askLoading" class="hidden mt-8 flex items-center gap-3 text-sm text-slate-400">
    <span class="spinner"></span> Thinking…
  </div>

</div>

<!-- ═══════════════ ADMIN TAB ═══════════════ -->
<div id="tab-admin" style="display:none" class="max-w-7xl mx-auto px-6 py-8 space-y-8">

  <!-- Sources section -->
  <section>
    <div class="flex items-center justify-between mb-5">
      <div>
        <h2 class="text-base font-semibold text-slate-800">Sources</h2>
        <p class="text-xs text-slate-400 mt-0.5">Manage and sync your connected knowledge sources</p>
      </div>
      <div class="flex items-center gap-2">
        <button onclick="rebuild(false)"
          class="btn text-sm px-4 py-2">
          Sync All
        </button>
        <button onclick="rebuild(true)"
          class="btn text-sm px-4 py-2">
          Full Rebuild All
        </button>
      </div>
    </div>
    <div id="sourcesGrid" class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
      <div class="text-slate-400 text-sm col-span-3 text-center py-8">Loading sources…</div>
    </div>
    <div id="rebuildAllStatus" class="mt-3 text-xs hidden"></div>
  </section>

  <!-- A: Index efficiency card -->
  <div id="efficiencyCard" class="hidden bg-slate-50 border border-slate-200 rounded-xl p-5">
    <div class="flex items-center justify-between mb-4">
      <p class="text-sm font-semibold text-slate-700">Index Efficiency — Embedding Token Savings</p>
      <span class="text-xs text-slate-400">text-embedding-3-small @ $0.02/1M tokens</span>
    </div>
    <div class="grid grid-cols-4 gap-4 text-center">
      <div class="bg-white rounded-lg p-3 border border-slate-200">
        <p class="text-xl font-bold text-slate-700" id="statEmbedded">—</p>
        <p class="text-xs text-slate-500 mt-1">Tokens embedded<br/>(child chunks only)</p>
      </div>
      <div class="bg-white rounded-lg p-3 border border-slate-200">
        <p class="text-xl font-bold text-slate-700" id="statFull">—</p>
        <p class="text-xs text-slate-500 mt-1">Tokens if embedding<br/>all chunks (naive)</p>
      </div>
      <div class="bg-white rounded-lg p-3 border border-slate-200">
        <p class="text-xl font-bold text-slate-700" id="statSaved">—</p>
        <p class="text-xs text-slate-500 mt-1">Tokens saved<br/><span id="statPct" class="font-semibold"></span></p>
      </div>
      <div class="bg-white rounded-lg p-3 border border-slate-200">
        <p class="text-xl font-bold text-slate-700" id="statCostSaved">—</p>
        <p class="text-xs text-slate-500 mt-1">Est. cost saved<br/>vs naive embed</p>
      </div>
    </div>
  </div>

  <!-- Indexed Pages -->
  <section>
    <div class="flex items-center justify-between mb-4">
      <h2 class="font-semibold text-slate-800">Indexed Pages</h2>
      <button onclick="loadPages()" class="btn text-sm px-3 py-1.5">
        Refresh
      </button>
    </div>
    <div id="loadingState" class="text-slate-400 text-sm py-12 text-center">Loading…</div>
    <div id="pagesContent" class="space-y-6 hidden"></div>
    <div id="emptyState" class="hidden text-center py-16 text-slate-400">
      <p class="font-medium">No pages indexed yet.</p>
      <p class="text-sm mt-1">Use a source card above to index your first pages.</p>
    </div>
  </section>

</div>

<!-- ═══════════════ GRAPH TAB ═══════════════ -->
<div id="tab-graph" style="display:none; height:calc(100vh - 100px); flex-direction:column;">

  <!-- Controls bar -->
  <div class="bg-white border-b border-slate-200 px-6 py-3 flex items-center gap-3 flex-wrap flex-shrink-0">
    <select id="graphSourceFilter"
      class="text-xs border border-slate-300 rounded-lg px-2 py-1.5 focus:outline-none focus:ring-1 focus:ring-slate-400">
      <option value="">All sources</option>
    </select>
    <input id="graphSearch" type="text" placeholder="Filter by entity name…"
      class="text-xs border border-slate-300 rounded-lg px-3 py-1.5 w-48 focus:outline-none focus:ring-1 focus:ring-slate-400" />
    <div class="flex items-center gap-1.5">
      <label class="text-xs text-slate-500">Top</label>
      <input id="graphLimit" type="number" value="200" min="10" max="500"
        class="w-20 text-xs border border-slate-300 rounded-lg px-2 py-1.5 focus:outline-none focus:ring-1 focus:ring-slate-400" />
      <label class="text-xs text-slate-500">entities</label>
    </div>
    <button onclick="loadGraph()" class="btn px-4 py-1.5">Load</button>
    <button onclick="resetGraph()" class="btn px-3 py-1.5">Reset</button>
    <span id="graphStatus" class="text-xs text-slate-400 ml-1"></span>
  </div>

  <!-- Canvas + overlays -->
  <div class="relative flex-1" style="min-height:0;">

    <div id="graphCanvas" class="w-full h-full bg-slate-50" style="position:absolute; inset:0;">
      <div class="flex items-center justify-center h-full text-slate-400 text-sm">
        Select a source and click Load to explore the entity graph.
      </div>
    </div>

    <!-- Entity detail panel -->
    <div id="nodePanel"
      style="display:none; position:absolute; top:16px; right:16px; z-index:10; width:240px;"
      class="bg-white rounded-xl border border-slate-200 shadow-lg p-4">
      <div class="flex items-center justify-between mb-3">
        <h3 class="font-semibold text-slate-800 text-sm">Entity Detail</h3>
        <button onclick="closeNodePanel()" class="text-slate-400 hover:text-slate-600 text-xl leading-none">&times;</button>
      </div>
      <div id="nodePanelContent" class="space-y-2 text-sm"></div>
    </div>

    <!-- Legend -->
    <div style="position:absolute; bottom:16px; left:16px; z-index:10; max-height:240px;"
      class="bg-white rounded-xl border border-slate-200 shadow p-3 overflow-y-auto">
      <p class="text-xs font-semibold text-slate-500 uppercase tracking-wide mb-2">Entity Types</p>
      <div id="graphLegend"><p class="text-xs text-slate-400">Load graph to see types</p></div>
    </div>

    <!-- Loading overlay -->
    <div id="graphLoading"
      style="display:none; position:absolute; inset:0; z-index:20;"
      class="bg-slate-50 bg-opacity-80 flex items-center justify-center">
      <span class="spinner"></span>
      <span class="ml-2 text-sm text-slate-500">Building graph…</span>
    </div>

  </div>
</div>

<!-- Directory browse modal -->
<div id="browseModal" class="hidden fixed inset-0 bg-black/50 z-50 flex items-center justify-center" onclick="if(event.target===this)closeBrowse()">
  <div class="bg-white rounded-xl shadow-xl w-[480px] max-h-[70vh] flex flex-col">

    <div class="flex items-center justify-between px-5 py-4 border-b border-slate-200">
      <h3 class="font-semibold text-slate-800 text-sm">Select Directory</h3>
      <button onclick="closeBrowse()" class="text-slate-400 hover:text-slate-600 text-lg leading-none">&times;</button>
    </div>

    <div class="px-4 py-2.5 border-b border-slate-100 bg-slate-50">
      <p id="browsePath" class="text-xs text-slate-500 font-mono truncate">/</p>
    </div>

    <div id="browseDirs" class="flex-1 overflow-y-auto p-2 min-h-[120px]"></div>

    <div class="px-5 py-4 border-t border-slate-200 flex items-center justify-between">
      <button id="browseParentBtn" onclick="browseUp()"
        class="text-sm text-slate-500 hover:text-slate-700 flex items-center gap-1 disabled:opacity-30 disabled:cursor-default">
        <svg class="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 19l-7-7 7-7"/>
        </svg>
        Parent
      </button>
      <button onclick="selectCurrentDir()" class="btn text-sm px-4 py-2">
        Select This Directory
      </button>
    </div>

  </div>
</div>

<!-- Toast container -->
<div id="toastContainer" class="fixed bottom-6 right-6 space-y-2 z-50"></div>

<script>
const SOURCE_LABELS = { notion:'Notion', confluence:'Confluence', local:'Local' };
const SOURCE_COLORS = { notion:'source-notion', confluence:'source-confluence', local:'source-local' };

const API_KEY = '__API_KEY__';
function key() { return API_KEY; }

function toast(msg, type='info') {
  const el = document.createElement('div');
  const colors = { info:'bg-slate-700 text-white', success:'bg-slate-700 text-white', error:'bg-slate-700 text-white' };
  el.className = `toast px-4 py-3 rounded-lg text-sm shadow-lg max-w-xs ${colors[type]}`;
  el.textContent = msg;
  document.getElementById('toastContainer').appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

function setStatus(id, msg, ok) {
  const el = document.getElementById(id);
  if (!el) return;
  el.className = `mt-2 text-xs ${ok ? 'text-slate-600' : 'text-slate-500'}`;
  el.textContent = msg;
  el.classList.remove('hidden');
  setTimeout(() => el.classList.add('hidden'), 5000);
}

function formatDate(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  return d.toLocaleDateString('en-GB', { day:'numeric', month:'short', year:'numeric' })
       + ' ' + d.toLocaleTimeString('en-GB', { hour:'2-digit', minute:'2-digit' });
}

function timeAgo(iso) {
  if (!iso) return 'Never';
  const diff = Date.now() - new Date(iso).getTime();
  const mins = Math.floor(diff / 60000);
  if (mins < 1) return 'Just now';
  if (mins < 60) return mins + ' min ago';
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return hrs + (hrs === 1 ? ' hr' : ' hrs') + ' ago';
  const days = Math.floor(hrs / 24);
  return days + (days === 1 ? ' day' : ' days') + ' ago';
}

function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

// ── Rebuild progress tracking ──────────────────────────────
// _rebuildingSet holds 'all', a source_type ('notion','confluence'), or a local source_id.
let _currentSources = [];
const _rebuildingSet = new Set();
let _rebuildStartedAt = null;
let _pollTimer = null;
let _pollCount = 0;
const _MAX_POLL = 120; // cap at 6 min (120 × 3 s)

function _srcIsRebuilding(s) {
  return _rebuildingSet.has('all') || _rebuildingSet.has(s.source_type) || _rebuildingSet.has(s.source_id);
}

function _saveRebuildState() {
  if (_rebuildingSet.size === 0) { sessionStorage.removeItem('knowa_rebuild'); return; }
  sessionStorage.setItem('knowa_rebuild', JSON.stringify({
    markers: [..._rebuildingSet],
    startedAt: _rebuildStartedAt ? _rebuildStartedAt.toISOString() : new Date().toISOString(),
  }));
}

function _restoreRebuildState() {
  const raw = sessionStorage.getItem('knowa_rebuild');
  if (!raw) return;
  try {
    const { markers, startedAt } = JSON.parse(raw);
    const started = new Date(startedAt);
    // Ignore state older than 10 minutes
    if (Date.now() - started.getTime() > 10 * 60 * 1000) { sessionStorage.removeItem('knowa_rebuild'); return; }
    markers.forEach(m => _rebuildingSet.add(m));
    _rebuildStartedAt = started;
    _pollCount = 0;
    _pollTimer = setInterval(_pollForCompletion, 3000);
  } catch (_) { sessionStorage.removeItem('knowa_rebuild'); }
}

function _startRebuild(marker) {
  _rebuildingSet.add(marker);
  _rebuildStartedAt = new Date();
  _pollCount = 0;
  _saveRebuildState();
  if (!_pollTimer) _pollTimer = setInterval(_pollForCompletion, 3000);
}

async function _pollForCompletion() {
  if (++_pollCount >= _MAX_POLL) { _stopPolling(false); return; }
  try {
    const res = await fetch('/admin/sources', { headers: { 'X-API-Key': key() } });
    if (!res.ok) return;
    const data = await res.json();
    _currentSources = data.sources;
    const started = _rebuildStartedAt;
    let anyDone = false;

    // 'all' — done when every source has last_synced_at after rebuild start
    if (_rebuildingSet.has('all') && data.sources.length > 0 &&
        data.sources.every(s => s.last_synced_at && new Date(s.last_synced_at) > started)) {
      _rebuildingSet.delete('all'); anyDone = true;
    }
    // per-type (notion / confluence)
    ['notion', 'confluence'].forEach(type => {
      if (!_rebuildingSet.has(type)) return;
      const srcs = data.sources.filter(s => s.source_type === type);
      if (!srcs.length || srcs.every(s => s.last_synced_at && new Date(s.last_synced_at) > started)) {
        _rebuildingSet.delete(type); anyDone = true;
      }
    });
    // per source_id (local)
    data.sources.forEach(s => {
      if (!_rebuildingSet.has(s.source_id)) return;
      if (s.last_synced_at && new Date(s.last_synced_at) > started) {
        _rebuildingSet.delete(s.source_id); anyDone = true;
      }
    });

    if (anyDone) { _saveRebuildState(); renderSourceCards(data.sources, data.configured); }
    if (_rebuildingSet.size === 0) _stopPolling(true);
  } catch (_) {}
}

function _stopPolling(success) {
  if (_pollTimer) { clearInterval(_pollTimer); _pollTimer = null; }
  _rebuildingSet.clear();
  sessionStorage.removeItem('knowa_rebuild');
  if (success) toast('Re-index complete! Reload the graph tab to see entities.', 'success');
}

const _REBUILDING_BANNER =
  '<div class="flex items-center gap-2 text-xs text-slate-600 bg-slate-50 border border-slate-200 rounded-lg px-3 py-2">' +
  '<span class="spinner"></span><span>Indexing in progress…</span></div>';

function fmt(n) {
  if (n == null) return '—';
  if (n >= 1_000_000) return (n/1_000_000).toFixed(1)+'M';
  if (n >= 1_000) return (n/1_000).toFixed(1)+'K';
  return n.toString();
}

async function loadStats() {
  try {
    const res = await fetch('/admin/stats', { headers: { 'X-API-Key': key() } });
    if (!res.ok) return;
    const s = await res.json();
    document.getElementById('statEmbedded').textContent = fmt(s.embedded_tokens);
    document.getElementById('statFull').textContent = fmt(s.naive_tokens);
    document.getElementById('statSaved').textContent = fmt(s.saved_tokens);
    document.getElementById('statPct').textContent = s.savings_pct + '% less';
    const costSaved = s.embedding_cost_naive - s.embedding_cost_actual;
    document.getElementById('statCostSaved').textContent = '$' + costSaved.toFixed(4);
    document.getElementById('efficiencyCard').classList.remove('hidden');
  } catch (_) {}
}

// ── Source cards ───────────────────────────────────────────
async function loadSources() {
  console.log('[knowa] loadSources called');
  const grid = document.getElementById('sourcesGrid');
  console.log('[knowa] sourcesGrid element:', grid);
  try {
    console.log('[knowa] fetching /admin/sources with key:', key());
    const res = await fetch('/admin/sources', { headers: { 'X-API-Key': key() } });
    console.log('[knowa] /admin/sources response status:', res.status, res.ok);
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      console.log('[knowa] /admin/sources error detail:', detail);
      grid.innerHTML = `<div class="text-red-500 text-sm col-span-3 py-4">Failed to load sources (${res.status}): ${detail.detail || res.statusText}</div>`;
      return;
    }
    const data = await res.json();
    console.log('[knowa] /admin/sources data:', data);
    renderSourceCards(data.sources, data.configured);
  } catch (e) {
    console.error('[knowa] loadSources error:', e);
    grid.innerHTML = `<div class="text-red-500 text-sm col-span-3 py-4">Error: ${e.message}</div>`;
  }
}

function statusDot(configured, lastSync) {
  if (!configured) return '<span class="text-xs text-slate-400">&#9679; Not configured</span>';
  if (!lastSync)   return '<span class="text-xs text-amber-500">&#9679; Ready to sync</span>';
  return '<span class="text-xs text-emerald-600">&#9679; Connected</span>';
}

function makeNotionCard(configured, pageCount, lastSync, rebuilding) {
  const dim = !configured ? 'opacity-60' : '';
  const actions = configured ? `
    <div class="mt-1">
      <label class="text-xs text-slate-500 block mb-1.5">Index page by ID</label>
      <div class="flex gap-1.5">
        <input id="pageIdInput" type="text" placeholder="32-char page ID"
          class="flex-1 min-w-0 text-sm border border-slate-300 rounded-lg px-3 py-2 focus:outline-none focus:ring-1 focus:ring-slate-400" />
        <button onclick="indexPage()" class="flex-shrink-0 btn text-xs px-3 py-2">
          Index
        </button>
      </div>
      <p class="text-xs text-slate-400 mt-1">Sub-pages are indexed automatically.</p>
      <div id="indexStatus" class="mt-1 text-xs hidden"></div>
    </div>
    <div class="grid grid-cols-2 gap-2 pt-1">
      <button onclick="rebuildSource('notion', false)"
        class="btn text-xs py-2">
        Incremental Sync
      </button>
      <button onclick="rebuildSource('notion', true)"
        class="btn text-xs py-2">
        Full Rebuild
      </button>
    </div>` :
    `<p class="text-xs text-slate-400 mt-1">Set <code class="bg-slate-100 px-1 rounded">NOTION_API_KEY</code> in your .env to connect.</p>`;
  return `
    <div class="bg-white rounded-xl border border-slate-200 shadow-sm p-5 flex flex-col gap-4 ${dim}">
      <div class="flex items-center justify-between">
        <span class="source-notion inline-flex items-center px-2.5 py-1 rounded-md text-sm font-semibold">Notion</span>
        ${statusDot(configured, lastSync)}
      </div>
      ${rebuilding ? _REBUILDING_BANNER : ''}
      <div class="grid grid-cols-2 gap-2 text-sm">
        <div class="bg-slate-50 rounded-lg p-3 text-center">
          <p class="text-lg font-bold text-slate-800">${pageCount.toLocaleString()}</p>
          <p class="text-xs text-slate-500 mt-0.5">Pages</p>
        </div>
        <div class="bg-slate-50 rounded-lg p-3 text-center">
          <p class="text-sm font-semibold text-slate-700 leading-tight mt-0.5">${timeAgo(lastSync)}</p>
          <p class="text-xs text-slate-500 mt-0.5">Last sync</p>
        </div>
      </div>
      ${actions}
    </div>`;
}

function makeConfluenceCard(configured, pageCount, lastSync, rebuilding) {
  const dim = !configured ? 'opacity-60' : '';
  const actions = configured ? `
    <div class="grid grid-cols-2 gap-2 pt-1">
      <button onclick="rebuildSource('confluence', false)"
        class="btn text-xs py-2">
        Incremental Sync
      </button>
      <button onclick="rebuildSource('confluence', true)"
        class="btn text-xs py-2">
        Full Rebuild
      </button>
    </div>` :
    `<p class="text-xs text-slate-400 mt-1">Set <code class="bg-slate-100 px-1 rounded">CONFLUENCE_BASE_URL</code>, <code class="bg-slate-100 px-1 rounded">CONFLUENCE_USERNAME</code>, <code class="bg-slate-100 px-1 rounded">CONFLUENCE_API_TOKEN</code>, and <code class="bg-slate-100 px-1 rounded">CONFLUENCE_SPACE_KEY</code> in your .env to connect.</p>`;
  return `
    <div class="bg-white rounded-xl border border-slate-200 shadow-sm p-5 flex flex-col gap-4 ${dim}">
      <div class="flex items-center justify-between">
        <span class="source-confluence inline-flex items-center px-2.5 py-1 rounded-md text-sm font-semibold">Confluence</span>
        ${statusDot(configured, lastSync)}
      </div>
      ${rebuilding ? _REBUILDING_BANNER : ''}
      <div class="grid grid-cols-2 gap-2 text-sm">
        <div class="bg-slate-50 rounded-lg p-3 text-center">
          <p class="text-lg font-bold text-slate-800">${pageCount.toLocaleString()}</p>
          <p class="text-xs text-slate-500 mt-0.5">Pages</p>
        </div>
        <div class="bg-slate-50 rounded-lg p-3 text-center">
          <p class="text-sm font-semibold text-slate-700 leading-tight mt-0.5">${timeAgo(lastSync)}</p>
          <p class="text-xs text-slate-500 mt-0.5">Last sync</p>
        </div>
      </div>
      ${actions}
    </div>`;
}

function makeLocalCard(source) {
  const label = source.label || source.source_id;
  const dirName = label.split('/').filter(Boolean).pop() || label;
  const sidAttr = escHtml(source.source_id);  // safe for HTML attribute value
  const rebuilding = _srcIsRebuilding(source);
  return `
    <div class="bg-white rounded-xl border border-slate-200 shadow-sm p-5 flex flex-col gap-4">
      <div class="flex items-center justify-between">
        <span class="source-local inline-flex items-center px-2.5 py-1 rounded-md text-sm font-semibold">Local</span>
        <span class="text-xs text-slate-400">&#9679; Indexed</span>
      </div>
      ${rebuilding ? _REBUILDING_BANNER : ''}
      <div>
        <p class="text-sm font-semibold text-slate-700 truncate" title="${sidAttr}">${escHtml(dirName)}</p>
        <p class="text-xs font-mono text-slate-400 truncate mt-0.5" title="${sidAttr}">${sidAttr}</p>
      </div>
      <div class="grid grid-cols-2 gap-2 text-sm">
        <div class="bg-slate-50 rounded-lg p-3 text-center">
          <p class="text-lg font-bold text-slate-800">${(source.page_count || 0).toLocaleString()}</p>
          <p class="text-xs text-slate-500 mt-0.5">Pages</p>
        </div>
        <div class="bg-slate-50 rounded-lg p-3 text-center">
          <p class="text-sm font-semibold text-slate-700 leading-tight mt-0.5">${timeAgo(source.last_synced_at)}</p>
          <p class="text-xs text-slate-500 mt-0.5">Last sync</p>
        </div>
      </div>
      <div class="grid grid-cols-2 gap-2">
        <button data-local-sid="${sidAttr}" data-local-full="false"
          class="local-src-btn btn text-xs py-2">
          Sync
        </button>
        <button data-local-sid="${sidAttr}" data-local-full="true"
          class="local-src-btn btn text-xs py-2">
          Full Rebuild
        </button>
      </div>
    </div>`;
}

function makeAddLocalCard() {
  return `
    <div class="rounded-xl border-2 border-dashed border-slate-200 p-5 flex flex-col gap-3">
      <div class="flex items-center gap-2">
        <svg class="w-4 h-4 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 4v16m8-8H4"/>
        </svg>
        <span class="text-sm font-semibold text-slate-500">Add Local Directory</span>
      </div>
      <p class="text-xs text-slate-400">Indexes .md, .txt, .pdf, .docx files recursively.</p>
      <div>
        <label class="text-xs text-slate-500 block mb-1.5">Directory path</label>
        <div class="flex gap-1.5">
          <input id="localDirInput" type="text" placeholder="/path/to/docs"
            class="flex-1 min-w-0 text-sm border border-slate-300 rounded-lg px-3 py-2 focus:outline-none focus:ring-1 focus:ring-slate-400" />
          <button id="localDirBrowseBtn" title="Browse filesystem"
            class="flex-shrink-0 border border-slate-300 bg-slate-50 hover:bg-slate-100 text-slate-600 rounded-lg px-2.5 py-2 transition">
            <svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M3 7v10a2 2 0 002 2h14a2 2 0 002-2V9a2 2 0 00-2-2h-6l-2-2H5a2 2 0 00-2 2z"/>
            </svg>
          </button>
        </div>
      </div>
      <div class="grid grid-cols-2 gap-2">
        <button onclick="indexLocalDir(false)" class="btn text-xs py-2">
          Index
        </button>
        <button onclick="indexLocalDir(true)" class="btn text-xs py-2">
          Full Index
        </button>
      </div>
      <div id="localDirStatus" class="text-xs hidden"></div>
    </div>`;
}

function renderSourceCards(sources, configured) {
  _currentSources = sources;
  const grid = document.getElementById('sourcesGrid');
  grid.className = 'space-y-4';

  const notionSrc  = sources.filter(s => s.source_type === 'notion');
  const confSrc    = sources.filter(s => s.source_type === 'confluence');
  const localSrc   = sources.filter(s => s.source_type === 'local');

  const notionPages    = notionSrc.reduce((n, s) => n + (s.page_count || 0), 0);
  const notionLastSync = notionSrc.length ? notionSrc.map(s => s.last_synced_at).filter(Boolean).sort().pop() : null;
  const confPages      = confSrc.reduce((n, s) => n + (s.page_count || 0), 0);
  const confLastSync   = confSrc.length ? confSrc.map(s => s.last_synced_at).filter(Boolean).sort().pop() : null;
  const notionRebuilding = notionSrc.some(s => _srcIsRebuilding(s));
  const confRebuilding   = confSrc.some(s => _srcIsRebuilding(s));

  // Row 1: Add Local Directory (full width)
  const addRow = makeAddLocalCard();

  // Row 2: Indexed local dirs — only rendered when at least one exists
  const localRow = localSrc.length ? `
    <div class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
      ${localSrc.map(s => makeLocalCard(s)).join('')}
    </div>` : '';

  // Row 3: Remote sources accordion (Notion + Confluence)
  const remoteRow = `
    <details class="border border-slate-200 rounded-xl bg-white overflow-hidden">
      <summary class="flex items-center justify-between px-5 py-4 cursor-pointer hover:bg-slate-50 transition list-none select-none">
        <div class="flex items-center gap-3">
          <span class="font-semibold text-sm text-slate-700">Remote Sources</span>
          <span class="text-xs text-slate-400">Notion · Confluence</span>
        </div>
        <svg class="details-chevron w-4 h-4 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 9l-7 7-7-7"/>
        </svg>
      </summary>
      <div class="px-5 pb-5 pt-4 border-t border-slate-100">
        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          ${makeNotionCard(configured.notion, notionPages, notionLastSync, notionRebuilding)}
          ${makeConfluenceCard(configured.confluence, confPages, confLastSync, confRebuilding)}
        </div>
      </div>
    </details>`;

  grid.innerHTML = addRow + localRow + remoteRow;

  // Bind local source rebuild buttons via data attributes (avoids onclick quoting issues with paths)
  grid.querySelectorAll('.local-src-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      rebuildLocalSource(btn.dataset.localSid, btn.dataset.localFull === 'true');
    });
  });

  const browseBtn = document.getElementById('localDirBrowseBtn');
  if (browseBtn) browseBtn.addEventListener('click', openBrowse);
}

// A full rebuild that would switch embedders is refused with 409 until confirmed.
async function postConfirmingEmbedderSwitch(url, opts) {
  const res = await fetch(url, opts);
  if (res.status !== 409 || !url.includes('full=true')) return res;
  const data = await res.clone().json();
  if (!confirm(data.detail + '\\n\\nProceed?')) return res;
  return fetch(url + (url.includes('?') ? '&' : '?') + 'confirm=true', opts);
}

async function rebuildSource(sourceType, full) {
  const params = new URLSearchParams({ source_type: sourceType });
  if (full) params.set('full', 'true');
  try {
    const res = await postConfirmingEmbedderSwitch('/admin/rebuild?' + params, { method:'POST', headers:{'X-API-Key': key()} });
    const data = await res.json();
    const label = SOURCE_LABELS[sourceType] || sourceType;
    if (res.ok) {
      toast(`${label}: ${full ? 'full rebuild' : 'incremental sync'} started.`, 'success');
      _startRebuild(sourceType);
      await loadSources();
    } else toast(data.detail || 'Failed.', 'error');
  } catch (e) { toast('Network error: ' + e.message, 'error'); }
}

async function rebuildLocalSource(sourceId, full) {
  const params = new URLSearchParams({ source_type: 'local', source_id: sourceId });
  if (full) params.set('full', 'true');
  try {
    const res = await postConfirmingEmbedderSwitch('/admin/rebuild?' + params, { method:'POST', headers:{'X-API-Key': key()} });
    const data = await res.json();
    if (res.ok) {
      toast(`Local: ${full ? 'full rebuild' : 'sync'} started.`, 'success');
      _startRebuild(sourceId);
      await loadSources();
    } else toast(data.detail || 'Failed.', 'error');
  } catch (e) { toast('Network error: ' + e.message, 'error'); }
}

// ── Ask ────────────────────────────────────────────────────
async function loadAskSources() {
  try {
    const res = await fetch('/admin/sources', { headers: { 'X-API-Key': key() } });
    if (!res.ok) return;
    const data = await res.json();
    const sel = document.getElementById('askSourceFilter');
    const prev = sel.value;
    sel.innerHTML = '<option value="">All sources</option>';
    data.sources.forEach(s => {
      const label = s.label || s.source_id;
      const opt = document.createElement('option');
      opt.value = s.source_id;
      opt.textContent = (SOURCE_LABELS[s.source_type] || s.source_type) + ': ' + label;
      sel.appendChild(opt);
    });
    if (prev) sel.value = prev;
  } catch (_) {}
}

async function askQuestion() {
  const question = document.getElementById('questionInput').value.trim();
  if (!question) { toast('Enter a question.', 'error'); return; }

  const mode = document.getElementById('responseMode').value;
  const sourceId = document.getElementById('askSourceFilter').value;
  const btn = document.getElementById('askBtn');
  btn.disabled = true;
  btn.textContent = '…';
  document.getElementById('answerCard').classList.add('hidden');
  document.getElementById('citationsCard').classList.add('hidden');
  document.getElementById('chunksCard').classList.add('hidden');
  document.getElementById('tokenBadge').classList.add('hidden');
  document.getElementById('askLoading').classList.remove('hidden');

  try {
    const res = await fetch('/query/stream', {
      method: 'POST',
      headers: { 'X-API-Key': key(), 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, response_mode: mode, source_id: sourceId || null }),
    });
    if (!res.ok) {
      const data = await res.json();
      toast(data.detail || 'Query failed.', 'error');
      return;
    }

    const answerEl = document.getElementById('answerText');
    answerEl.textContent = '';
    let streamStarted = false;

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split('\\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const event = JSON.parse(line.slice(6));
        if (event.type === 'token') {
          if (!streamStarted) {
            streamStarted = true;
            document.getElementById('askLoading').classList.add('hidden');
            document.getElementById('answerCard').classList.remove('hidden');
          }
          answerEl.textContent += event.text;
        } else if (event.type === 'done') {
          renderAnswer(event);
        }
      }
    }
  } catch (e) {
    toast('Network error: ' + e.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Ask';
    document.getElementById('askLoading').classList.add('hidden');
  }
}

function renderAnswer(data) {
  document.getElementById('answerText').textContent = data.answer || '';
  document.getElementById('answerCard').classList.remove('hidden');

  // B: token savings badge
  const ts = data.token_stats;
  if (ts) {
    document.getElementById('badgeUsed').textContent = fmt(ts.context_tokens_used);
    document.getElementById('badgeFull').textContent = fmt(ts.full_content_tokens);
    document.getElementById('badgePct').textContent = ts.savings_pct + '%';
    document.getElementById('tokenBadge').classList.remove('hidden');
  }

  const citCard = document.getElementById('citationsCard');
  const citList = document.getElementById('citationsList');
  if (data.citations && data.citations.length) {
    citList.innerHTML = data.citations.map(c => {
      const title = (c.title || c.page_id || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
      const isLocal = c.url && c.url.startsWith('file://');
      const href = isLocal
        ? `/admin/file?path=${encodeURIComponent(decodeURIComponent(c.url.slice(7)))}&key=${encodeURIComponent(key())}`
        : c.url || null;
      const nameEl = href
        ? `<a href="${href}" target="_blank" rel="noopener noreferrer" class="text-slate-700 hover:underline font-medium">${title}</a>`
        : `<span class="font-medium text-slate-700">${title}</span>`;
      const srcLabel = (c.source_type || '') + (isLocal ? ' · local' : '');
      return `
        <li class="flex items-start gap-2 text-sm">
          <span class="mt-0.5 inline-block w-2 h-2 rounded-full bg-slate-400 flex-shrink-0"></span>
          <span>${nameEl}<span class="text-slate-400 ml-1 text-xs">${srcLabel}</span></span>
        </li>`;
    }).join('');
    citCard.classList.remove('hidden');
  } else {
    citCard.classList.add('hidden');
  }

  const chunkCard = document.getElementById('chunksCard');
  const chunkList = document.getElementById('chunksList');
  if (data.chunks && data.chunks.length) {
    chunkList.innerHTML = data.chunks.map((c, i) => `
      <div class="border border-slate-100 rounded-lg p-3">
        <div class="flex justify-between text-xs text-slate-400 mb-1">
          <span>Chunk ${i+1}</span>
          <span>score: ${c.score != null ? c.score.toFixed(3) : '—'}</span>
        </div>
        <p class="text-xs text-slate-600 leading-relaxed">${c.content}</p>
      </div>`).join('');
    chunkCard.classList.remove('hidden');
  } else {
    chunkCard.classList.add('hidden');
  }
}

// ── Admin / pages ──────────────────────────────────────────
async function loadPages() {
  document.getElementById('loadingState').textContent = 'Loading…';
  document.getElementById('loadingState').classList.remove('hidden');
  document.getElementById('pagesContent').classList.add('hidden');
  document.getElementById('emptyState').classList.add('hidden');
  try {
    const res = await fetch('/admin/pages', { headers: { 'X-API-Key': key() } });
    if (!res.ok) { toast('Failed to load pages — check your API key.', 'error'); return; }
    renderPages(await res.json());
  } catch (e) {
    toast('Network error: ' + e.message, 'error');
  } finally {
    document.getElementById('loadingState').classList.add('hidden');
  }
}

function renderPages(data) {
  const container = document.getElementById('pagesContent');
  const sources = Object.keys(data);
  if (!sources.length) { document.getElementById('emptyState').classList.remove('hidden'); return; }

  container.innerHTML = '';
  sources.sort().forEach(source => {
    const pages = data[source];
    const label = SOURCE_LABELS[source] || source;
    const badge = SOURCE_COLORS[source] || 'source-default';
    const sec = document.createElement('div');
    sec.className = 'bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden';
    sec.innerHTML = `
      <div class="px-5 py-4 border-b border-slate-100 flex items-center gap-3">
        <span class="inline-flex items-center px-2.5 py-1 rounded-md text-sm font-semibold ${badge}">${label}</span>
        <span class="text-slate-500 text-sm">${pages.length} page${pages.length !== 1 ? 's' : ''}</span>
      </div>
      <div class="overflow-x-auto">
        <table class="w-full text-sm">
          <thead><tr class="border-b border-slate-100">
            <th class="text-left px-5 py-3 text-xs font-semibold text-slate-500 uppercase tracking-wide w-1/2">Title</th>
            <th class="text-left px-5 py-3 text-xs font-semibold text-slate-500 uppercase tracking-wide">Page ID</th>
            <th class="text-right px-5 py-3 text-xs font-semibold text-slate-500 uppercase tracking-wide">Chunks</th>
            <th class="text-right px-5 py-3 text-xs font-semibold text-slate-500 uppercase tracking-wide">Indexed</th>
          </tr></thead>
          <tbody>
            ${pages.map(p => `
              <tr class="border-b border-slate-50 last:border-0">
                <td class="px-5 py-3">${p.url && !p.url.startsWith('file://')
                  ? `<a href="${p.url}" target="_blank" rel="noopener noreferrer" class="text-slate-700 hover:underline font-medium">${p.title||'Untitled'}</a>`
                  : `<span class="font-medium text-slate-800">${p.title||'Untitled'}</span>`}</td>
                <td class="px-5 py-3 text-slate-400 font-mono text-xs">${p.id.replace(/-/g,'').substring(0,12)}…</td>
                <td class="px-5 py-3 text-right text-slate-600">${p.chunk_count??0}</td>
                <td class="px-5 py-3 text-right text-slate-400 text-xs">${formatDate(p.indexed_at)}</td>
              </tr>`).join('')}
          </tbody>
        </table>
      </div>`;
    container.appendChild(sec);
  });
  container.classList.remove('hidden');
}

async function indexPage() {
  const pageId = document.getElementById('pageIdInput').value.trim().replace(/-/g, '');
  if (!pageId) { toast('Enter a page ID.', 'error'); return; }
  try {
    const res = await fetch(`/admin/index-page?page_id=${encodeURIComponent(pageId)}`, {
      method:'POST', headers:{'X-API-Key': key()}
    });
    const data = await res.json();
    if (res.ok) { setStatus('indexStatus', '✓ ' + data.message, true); toast('Indexing started.', 'success'); }
    else { setStatus('indexStatus', data.detail||'Error', false); toast('Failed to start indexing.', 'error'); }
  } catch (e) { toast('Network error: ' + e.message, 'error'); }
}

async function indexLocalDir(full) {
  const dir = document.getElementById('localDirInput').value.trim();
  if (!dir) { toast('Enter a directory path.', 'error'); return; }
  try {
    const url = full ? '/admin/index-local-dir?full=true' : '/admin/index-local-dir';
    const res = await postConfirmingEmbedderSwitch(url, {
      method:'POST',
      headers:{'X-API-Key': key(), 'Content-Type':'application/json'},
      body: JSON.stringify({ directory: dir }),
    });
    const data = await res.json();
    if (res.ok) {
      setStatus('localDirStatus', '✓ ' + data.message, true);
      toast('Directory indexing started.', 'success');
      _startRebuild(dir);
      await loadSources();
    } else { setStatus('localDirStatus', data.detail||'Error', false); toast('Failed to start indexing.', 'error'); }
  } catch (e) { toast('Network error: ' + e.message, 'error'); }
}

async function rebuild(full) {
  try {
    const res = await postConfirmingEmbedderSwitch(full ? '/admin/rebuild?full=true' : '/admin/rebuild', {
      method:'POST', headers:{'X-API-Key': key()}
    });
    const data = await res.json();
    if (res.ok) {
      setStatus('rebuildAllStatus', '✓ ' + data.message, true);
      toast((full ? 'Full rebuild' : 'Incremental sync') + ' started for all sources.', 'success');
      _startRebuild('all');
      await loadSources();
    } else {
      setStatus('rebuildAllStatus', data.detail||'Error', false);
      toast('Failed to trigger rebuild.', 'error');
    }
  } catch (e) { toast('Network error: ' + e.message, 'error'); }
}

// ── Directory browser ─────────────────────────────────────
let _browseParent = null;

function openBrowse() {
  document.getElementById('browseModal').classList.remove('hidden');
  const current = document.getElementById('localDirInput').value.trim();
  browseNavigate(current || '/');
}

function closeBrowse() {
  document.getElementById('browseModal').classList.add('hidden');
}

function browseUp() {
  if (_browseParent) browseNavigate(_browseParent);
}

function selectCurrentDir() {
  document.getElementById('localDirInput').value = document.getElementById('browsePath').textContent;
  closeBrowse();
}

async function browseNavigate(path) {
  try {
    const res = await fetch('/admin/browse?path=' + encodeURIComponent(path), {
      headers: { 'X-API-Key': key() }
    });
    if (!res.ok) { toast('Cannot read that path.', 'error'); return; }
    const data = await res.json();
    _browseParent = data.parent;
    document.getElementById('browsePath').textContent = data.path;
    document.getElementById('browseParentBtn').disabled = !data.parent;

    const container = document.getElementById('browseDirs');
    if (!data.dirs.length) {
      container.innerHTML = '<p class="text-xs text-slate-400 text-center py-8">No subdirectories</p>';
      return;
    }
    container.innerHTML = data.dirs.map(d => {
      const name = d.split(/[\\/]/).pop() || d;
      return `<button data-path="${escHtml(d)}"
        class="w-full text-left flex items-center gap-2.5 px-3 py-2 rounded-lg hover:bg-slate-100 text-sm text-slate-700 transition group">
        <svg class="w-4 h-4 text-slate-400 group-hover:text-emerald-500 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M3 7v10a2 2 0 002 2h14a2 2 0 002-2V9a2 2 0 00-2-2h-6l-2-2H5a2 2 0 00-2 2z"/>
        </svg>
        <span>${escHtml(name)}</span>
      </button>`;
    }).join('');
    container.querySelectorAll('button[data-path]').forEach(btn => {
      btn.addEventListener('click', () => browseNavigate(btn.dataset.path));
    });
  } catch (e) {
    toast('Browse error: ' + e.message, 'error');
  }
}

_restoreRebuildState();
loadAskSources();
loadStats();
loadSources();
loadPages();

// ── Graph visualization ────────────────────────────────────
const ENTITY_COLORS = {
  PERSON:      { background:'#7c3aed', border:'#5b21b6', highlight:{ background:'#8b5cf6', border:'#7c3aed' } },
  ORG:         { background:'#2563eb', border:'#1d4ed8', highlight:{ background:'#3b82f6', border:'#2563eb' } },
  GPE:         { background:'#059669', border:'#047857', highlight:{ background:'#10b981', border:'#059669' } },
  PRODUCT:     { background:'#d97706', border:'#b45309', highlight:{ background:'#f59e0b', border:'#d97706' } },
  LOC:         { background:'#10b981', border:'#059669', highlight:{ background:'#34d399', border:'#10b981' } },
  WORK_OF_ART: { background:'#db2777', border:'#be185d', highlight:{ background:'#ec4899', border:'#db2777' } },
  FACILITY:    { background:'#0891b2', border:'#0e7490', highlight:{ background:'#22d3ee', border:'#0891b2' } },
  EVENT:       { background:'#7c3aed', border:'#6d28d9', highlight:{ background:'#a78bfa', border:'#7c3aed' } },
};
const _DEFAULT_COLOR = { background:'#94a3b8', border:'#64748b', highlight:{ background:'#cbd5e1', border:'#94a3b8' } };

let _graphNetwork = null;

function _entityColor(type) {
  return ENTITY_COLORS[type] || _DEFAULT_COLOR;
}

async function populateGraphSourceFilter() {
  try {
    const res = await fetch('/admin/sources', { headers: { 'X-API-Key': key() } });
    if (!res.ok) return;
    const data = await res.json();
    const sel = document.getElementById('graphSourceFilter');
    // Preserve selection
    const prev = sel.value;
    sel.innerHTML = '<option value="">All sources</option>';
    data.sources.forEach(s => {
      const label = s.label || s.source_id;
      const opt = document.createElement('option');
      opt.value = s.source_id;
      opt.textContent = (SOURCE_LABELS[s.source_type] || s.source_type) + ': ' + label;
      sel.appendChild(opt);
    });
    if (prev) sel.value = prev;
  } catch (_) {}
}

async function loadGraph() {
  if (typeof vis === 'undefined') {
    document.getElementById('graphStatus').textContent = 'Graph library still loading — please try again in a moment.';
    return;
  }
  const sourceId = document.getElementById('graphSourceFilter').value;
  const search   = document.getElementById('graphSearch').value.trim();
  const limit    = parseInt(document.getElementById('graphLimit').value) || 200;

  document.getElementById('graphLoading').style.display = 'flex';
  document.getElementById('graphStatus').textContent = '';

  try {
    const params = new URLSearchParams({ limit: String(limit) });
    if (sourceId) params.set('source_id', sourceId);
    if (search)   params.set('search', search);

    const res = await fetch('/admin/graph?' + params, { headers: { 'X-API-Key': key() } });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      const detail = err.detail || 'Failed to load graph.';
      document.getElementById('graphCanvas').innerHTML =
        '<div style="display:flex;align-items:center;justify-content:center;height:100%;padding:24px;">' +
        '<p class="text-slate-500 text-sm text-center" style="max-width:460px;">' + escHtml(detail) + '</p></div>';
      document.getElementById('graphStatus').textContent = '';
      return;
    }
    const data = await res.json();

    renderGraph(data);

    const shown = data.nodes.length;
    const phys  = data.total_physical_nodes || 0;
    if (shown > 0) {
      document.getElementById('graphStatus').textContent =
        shown + ' entities · ' + data.edges.length + ' connections' +
        (phys > shown ? ' (' + phys.toLocaleString() + ' raw nodes total)' : '');
    } else if (phys > 0) {
      document.getElementById('graphStatus').textContent = phys.toLocaleString() + ' raw nodes in DB — adjust filters';
    }

    renderGraphLegend(data.nodes);
  } catch (e) {
    toast('Network error: ' + e.message, 'error');
  } finally {
    document.getElementById('graphLoading').style.display = 'none';
  }
}

function renderGraph(data) {
  const canvas = document.getElementById('graphCanvas');

  if (_graphNetwork) { _graphNetwork.destroy(); _graphNetwork = null; }

  if (!data.nodes.length) {
    const phys  = data.total_physical_nodes || 0;
    const pages = data.total_pages || 0;
    let msg, hint;
    if (phys === 0 && pages === 0) {
      msg  = 'No documents indexed yet. Index a source from the Admin tab first.';
      hint = '';
    } else if (phys === 0 && pages > 0) {
      if (!data.spacy_available) {
        msg  = 'spaCy model not installed — graph extraction is disabled.';
        hint = '<p class="text-xs text-slate-400 mt-1">Fix: run <code class="bg-slate-100 px-1 rounded font-mono">python -m spacy download en_core_web_sm</code> then restart the server and re-index your sources.</p>';
      } else {
        msg  = pages + ' page' + (pages === 1 ? '' : 's') + ' indexed but no entities extracted. ' +
               'This usually means your documents were indexed before spaCy was set up. ' +
               'Run a Full Rebuild to re-index with graph extraction enabled.';
        hint = '<button onclick="graphRebuildAll()" class="mt-3 btn text-xs px-4 py-2">' +
               'Full Rebuild All Sources</button>' +
               '<p class="text-xs text-slate-400 mt-2">Or use the Full Rebuild buttons on the Admin tab per source.</p>';
      }
    } else {
      msg  = 'No entities match the current filter. Try clearing the search or selecting a different source.';
      hint = '';
    }
    canvas.innerHTML = '<div style="display:flex; flex-direction:column; align-items:center; justify-content:center; height:100%; gap:4px; padding:24px;">' +
      '<p class="text-slate-500 text-sm text-center" style="max-width:420px;">' + msg + '</p>' +
      hint +
      '</div>';
    return;
  }

  canvas.innerHTML = '';  // clear placeholder

  const maxEdges = Math.max(...data.nodes.map(n => n.edge_count), 1);

  const visNodes = new vis.DataSet(data.nodes.map(n => {
    const size  = 10 + Math.round(Math.log1p(n.edge_count) / Math.log1p(maxEdges) * 30);
    const color = _entityColor(n.entity_type);
    return {
      id:    n.id,
      label: n.label,
      title: n.label + '\\nType: ' + n.entity_type + '\\nPages: ' + n.page_count + '\\nConnections: ' + n.edge_count,
      size,
      color,
      font: { color: '#1e293b', size: 11 },
      borderWidth: 1.5,
      _raw: n,
    };
  }));

  const visEdges = new vis.DataSet(data.edges.map(e => ({
    from:  e.from,
    to:    e.to,
    value: e.weight,
    title: 'Co-occurrences: ' + e.weight,
    color: { color: '#cbd5e1', highlight: '#94a3b8', hover: '#94a3b8' },
    width: Math.min(Math.max(1, Math.round(e.weight / 3)), 5),
    smooth: { type: 'continuous' },
  })));

  _graphNetwork = new vis.Network(
    canvas,
    { nodes: visNodes, edges: visEdges },
    {
      physics: {
        stabilization: { iterations: 150, updateInterval: 25 },
        barnesHut: { gravitationalConstant: -8000, springConstant: 0.001, springLength: 200 },
      },
      interaction: { hover: true, tooltipDelay: 100, hideEdgesOnDrag: true },
      nodes: { shape: 'dot' },
      edges: { arrows: '', smooth: { type: 'continuous' } },
    }
  );

  _graphNetwork.on('click', function(params) {
    if (params.nodes.length) {
      const node = visNodes.get(params.nodes[0]);
      if (node) showNodePanel(node._raw);
    } else {
      closeNodePanel();
    }
  });
}

function showNodePanel(node) {
  const color = _entityColor(node.entity_type);
  document.getElementById('nodePanelContent').innerHTML =
    '<div class="flex items-center gap-2 mb-1">' +
      '<span style="display:inline-block; width:12px; height:12px; border-radius:50%; background:' + color.background + '; flex-shrink:0;"></span>' +
      '<span class="font-semibold text-slate-800 break-all">' + escHtml(node.label) + '</span>' +
    '</div>' +
    '<div class="grid grid-cols-2 gap-2 mt-3">' +
      '<div class="bg-slate-50 rounded-lg p-2 text-center">' +
        '<p class="text-sm font-bold text-slate-800">' + node.page_count + '</p>' +
        '<p class="text-xs text-slate-400">Pages</p>' +
      '</div>' +
      '<div class="bg-slate-50 rounded-lg p-2 text-center">' +
        '<p class="text-sm font-bold text-slate-800">' + node.edge_count + '</p>' +
        '<p class="text-xs text-slate-400">Connections</p>' +
      '</div>' +
    '</div>' +
    '<p class="text-xs text-slate-400 mt-3">Type: <span class="font-medium text-slate-600">' + escHtml(node.entity_type) + '</span></p>';
  document.getElementById('nodePanel').style.display = 'block';
}

function closeNodePanel() {
  document.getElementById('nodePanel').style.display = 'none';
}

async function graphRebuildAll() {
  try {
    const res = await postConfirmingEmbedderSwitch('/admin/rebuild?full=true', { method:'POST', headers:{'X-API-Key': key()} });
    const data = await res.json();
    if (res.ok) {
      toast('Full rebuild started. Switch to the Admin tab to track progress.', 'success');
      _startRebuild('all');
    } else {
      toast(data.detail || 'Failed to start rebuild.', 'error');
    }
  } catch (e) { toast('Network error: ' + e.message, 'error'); }
}

function resetGraph() {
  if (_graphNetwork) { _graphNetwork.destroy(); _graphNetwork = null; }
  document.getElementById('graphCanvas').innerHTML =
    '<div class="flex items-center justify-center h-full text-slate-400 text-sm">Select a source and click Load to explore the entity graph.</div>';
  document.getElementById('graphStatus').textContent = '';
  document.getElementById('graphSearch').value = '';
  document.getElementById('graphLimit').value = '200';
  document.getElementById('graphSourceFilter').value = '';
  closeNodePanel();
  renderGraphLegend([]);
}

function renderGraphLegend(nodes) {
  const types = [...new Set(nodes.map(n => n.entity_type))].sort();
  const container = document.getElementById('graphLegend');
  if (!types.length) {
    container.innerHTML = '<p class="text-xs text-slate-400">Load graph to see types</p>';
    return;
  }
  container.innerHTML = types.map(t => {
    const c = _entityColor(t);
    return '<div class="flex items-center gap-2">' +
      '<span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:' + c.background + '; flex-shrink:0;"></span>' +
      '<span class="text-xs text-slate-600">' + escHtml(t) + '</span>' +
      '</div>';
  }).join('');
}
</script>
</body>
</html>"""
