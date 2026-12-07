import re
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

from knowa.config import settings
from knowa.indexing.embedder import embed_query
from knowa.storage.chunk_store import get_parent_chunks_batch, get_token_stats, search_chunks
from knowa.storage.graph_backend import get_graph_backend
from knowa.storage.index_metadata import (
    align_empty_index_column,
    runtime_embedder_info,
    validate_embedding_compat,
)
from knowa.storage.page_store import get_pages_by_ids, search_pages

_client: OpenAI | None = None

# Token stats TTL cache — avoids a full table scan on every query
_stats_cache: dict = {}
_stats_cache_ts: float = 0.0
_STATS_TTL = 300.0


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


def _get_token_stats_cached(source_id: str | None = None) -> dict:
    global _stats_cache, _stats_cache_ts
    now = time.monotonic()
    cache_key = source_id or "__all__"
    if cache_key in _stats_cache and now - _stats_cache_ts < _STATS_TTL:
        return _stats_cache[cache_key]
    stats = get_token_stats(source_id)
    _stats_cache[cache_key] = stats
    _stats_cache_ts = now
    return stats


def _extract_search_terms(question: str) -> list[str]:
    raw = question.replace(",", " ").replace(".", " ").replace("?", " ").split()
    seen: set[str] = set()
    terms: list[str] = []
    for w in raw:
        lw = w.lower()
        if len(lw) > 3 and lw not in seen:
            seen.add(lw)
            terms.append(w)
    return terms


def _run_vector_search(
    question: str,
    source_id: str | None,
    embedder=None,
) -> tuple[list[dict], dict[str, dict]]:
    """Embed query, search chunks, batch-fetch parent chunks. Returns (child_results, parents)."""
    if embedder is not None:
        query_vec = embedder.embed([question])[0]
    else:
        query_vec = embed_query(question)
    child_results = search_chunks(query_vec, top_k=settings.top_k_chunks, source_id=source_id)
    parent_ids = [r["parent_id"] for r in child_results if r.get("parent_id")]
    parents = get_parent_chunks_batch(parent_ids)
    return child_results, parents


def _build_numbered_sources(
    child_results: list[dict],
    page_results: list[dict],
    page_cache: dict[str, dict],
) -> list[dict]:
    """Deduplicated numbered list of source pages from all retrieval paths."""
    seen: set[str] = set()
    sources: list[dict] = []
    for pid in [r.get("page_id") for r in child_results] + [p["id"] for p in page_results]:
        if pid and pid not in seen:
            page = page_cache.get(pid)
            if page:
                seen.add(pid)
                sources.append({
                    "num": len(sources) + 1,
                    "page_id": pid,
                    "title": page["title"],
                    "url": page.get("url"),
                    "source_type": page.get("source_type"),
                })
    return sources


def _format_chunks(
    child_results: list[dict],
    parents: dict[str, dict],
    page_num: dict[str, int],
) -> tuple[str, int]:
    """Expand child chunks to parents, prefix each with [Doc N].
    Returns (context_text, parent_tokens_used)."""
    seen_parents: set[str] = set()
    context_parts: list[str] = []
    parent_tokens_used: int = 0

    for result in child_results:
        parent_id = result.get("parent_id")
        page_id = result.get("page_id")
        prefix = f"[Doc {page_num[page_id]}]\n" if page_id in page_num else ""

        if parent_id and parent_id not in seen_parents:
            parent = parents.get(parent_id)
            if parent:
                context_parts.append(prefix + parent["content"])
                seen_parents.add(parent_id)
                parent_tokens_used += parent.get("token_count") or 0
        elif not parent_id:
            context_parts.append(prefix + result["content"])
            parent_tokens_used += result.get("token_count") or 0

    return "\n\n---\n\n".join(context_parts), parent_tokens_used


# The system prompt asks for "Sources: 1, 3" on its own line at the very end, but the model
# routinely appends it to the last sentence instead ("...by event volume. Sources: 28"). Both
# forms have to be recognised — requiring a leading newline left the suffix sitting in the
# answer text and silently dropped citation filtering back to "everything retrieved".
# The (?:^|(?<=\s)) guard stops the pattern firing inside a word such as "Datasources:".
_SOURCES_PREFIX = r'(?:^|(?<=\s))\*{0,2}Sources\*{0,2}\s*:'
# Anchored form used on the complete answer: the suffix must be the final line.
_SOURCES_SUFFIX_RE = re.compile(_SOURCES_PREFIX + r'\s*([^\n]*?)\s*$', re.IGNORECASE)


def _extract_cited_sources(
    raw_answer: str,
    numbered_sources: list[dict],
) -> tuple[str, list[dict]]:
    """Parse 'Sources: N, M, ...' appended by the LLM.
    Returns (clean_answer, citations). Falls back to all retrieved sources if
    the LLM didn't follow the format."""
    m = _SOURCES_SUFFIX_RE.search(raw_answer)
    if not m:
        # LLM ignored the instruction — fall back to all retrieved sources
        return raw_answer.strip(), [
            {"page_id": s["page_id"], "title": s["title"],
             "url": s.get("url"), "source_type": s.get("source_type")}
            for s in numbered_sources
        ]
    sources_str = m.group(1).strip()
    clean_answer = raw_answer[:m.start()].strip()
    if not sources_str or sources_str.lower() == "none":
        return clean_answer, []
    used_nums = {int(n) for n in re.findall(r'\d+', sources_str)}
    citations = [
        {"page_id": s["page_id"], "title": s["title"],
         "url": s.get("url"), "source_type": s.get("source_type")}
        for s in numbered_sources if s["num"] in used_nums
    ]
    return clean_answer, citations


def _format_graph(graph_results: list[dict]) -> str:
    lines = []
    for r in graph_results:
        lines.append(
            f"{r['label']} ({r['entity_type']}) -- {r['relation']} --> "
            f"{r['target_label']} ({r['target_type']})"
        )
    return "\n".join(lines)


# Unanchored form used while streaming, where the numbers have not arrived yet. It drops the
# `^` alternative on purpose: the streaming buffer holds only the last _TAIL_SIZE characters,
# so its position 0 is an arbitrary cut inside the text, and `^` there matched the tail of
# words like "datasources:" — truncating the answer mid-sentence. Requiring a real preceding
# space is safe because the buffer always retains it (" Sources:" is 9 chars, well under
# _TAIL_SIZE). An answer that opens with the suffix and nothing else streams through
# unstripped; _extract_cited_sources still parses it off the completed text.
_SOURCES_PATTERN = re.compile(r'(?<=\s)\*{0,2}Sources\*{0,2}\s*:', re.IGNORECASE)
# Keep this many trailing chars buffered to catch the pattern split across chunks.
_TAIL_SIZE = 24


def _prepare_query(
    question: str,
    history: list[dict] | None,
    source_id: str | None,
    use_index: bool,
    raw_context: str | None,
    use_fts: bool = True,
    use_graph: bool = True,
) -> dict:
    """Run retrieval and build the messages list. Shared by query() and stream_query().

    use_fts / use_graph disable individual retrieval paths for ablation experiments.
    Both default to True, so normal callers are unaffected. Vector search is always on
    when use_index is True — it is the baseline arm, not an ablatable path."""
    if use_index:
        search_terms = _extract_search_terms(question)
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_vector = pool.submit(_run_vector_search, question, source_id)
            f_fts = (
                pool.submit(search_pages, question, settings.top_k_pages, source_id)
                if use_fts else None
            )
            f_graph = (
                pool.submit(
                    get_graph_backend().search_many,
                    search_terms[:6], settings.top_k_graph, source_id,
                )
                if use_graph else None
            )
            child_results, parents = f_vector.result()
            page_results = f_fts.result() if f_fts is not None else []
            graph_results = f_graph.result() if f_graph is not None else []

        all_page_ids = list(dict.fromkeys(
            [r["page_id"] for r in child_results if r.get("page_id")] +
            [p["id"] for p in page_results]
        ))
        page_cache = get_pages_by_ids(all_page_ids)
        numbered_sources = _build_numbered_sources(child_results, page_results, page_cache)
        page_num = {s["page_id"]: s["num"] for s in numbered_sources}
        rag_context, rag_tokens = _format_chunks(child_results, parents, page_num)
        page_context = "\n\n".join(
            f"[Doc {page_num[p['id']]}]\n" + (page_cache.get(p["id"]) or {}).get("content", "")
            for p in page_results if p["id"] in page_num
        )
        graph_context = _format_graph(graph_results)
    else:
        child_results = []
        rag_context = raw_context or ""
        rag_tokens = len(rag_context) // 4
        page_context = graph_context = ""
        page_results, graph_results = [], []
        page_cache = {}
        numbered_sources, page_num = [], {}

    if use_index:
        system_prompt = (
            "You are a knowledgeable assistant with access to the organization's wiki. "
            "Answer the question using only the provided context. "
            "Be concise and accurate. "
            "If the context does not contain enough information, say so. "
            "Write in plain prose — do not use markdown formatting such as bold, italics, "
            "headers, or bullet points. "
            "At the very end of your response, on its own line, write: "
            "Sources: followed by a comma-separated list of the Doc numbers you drew from "
            "(e.g. Sources: 1, 3). If you used none, write Sources: none."
        )
        user_prompt_parts = ["## Context\n"]
        if rag_context:
            user_prompt_parts.append(f"### Document Chunks\n{rag_context}\n")
        if page_context:
            user_prompt_parts.append(f"### Full Pages\n{page_context}\n")
        if graph_context:
            user_prompt_parts.append(f"### Entity Relationships\n{graph_context}\n")
        user_prompt_parts.append(f"\n## Question\n{question}")
    else:
        system_prompt = (
            "You are a knowledgeable assistant. Answer the question using the provided documents. "
            "Be concise and cite sources when relevant. "
            "Write in plain prose — do not use markdown formatting such as bold, italics, "
            "headers, or bullet points."
        )
        user_prompt_parts = (
            [f"## Documents\n{rag_context}\n\n## Question\n{question}"]
            if rag_context else [question]
        )

    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    if history:
        trimmed = history[-10:] if len(history) > 10 else history
        if trimmed and trimmed[0]["role"] != "user":
            trimmed = trimmed[1:]
        messages.extend(trimmed)
    messages.append({"role": "user", "content": "\n".join(user_prompt_parts)})

    return {
        "messages": messages,
        "numbered_sources": numbered_sources,
        "child_results": child_results,
        "page_cache": page_cache,
        "page_results": page_results,
        "graph_results": graph_results,
        "rag_tokens": rag_tokens,
        "page_context": page_context,
        "graph_context": graph_context,
    }


def retrieve(
    question: str,
    embedder=None,
    source_id: str | None = None,
) -> list:
    """
    Hybrid retrieval across vector and FTS indexes.
    Returns list[RetrievedChunk] — no LLM calls.

    embedder must match the one used at index time (same model / dimensions).
    source_id accepts either a raw source_id or a friendly label.

    Raises :class:`knowa.exceptions.EmbeddingMismatchError` before querying
    when the runtime embedder config differs from the stored index.
    """
    from knowa.retrieval.types import RetrievedChunk

    validate_embedding_compat(embedder)
    align_empty_index_column(runtime_embedder_info(embedder)[2])

    search_terms = _extract_search_terms(question)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_vector = pool.submit(_run_vector_search, question, source_id, embedder)
        f_fts = pool.submit(search_pages, question, settings.top_k_pages, source_id)
        child_results, parents = f_vector.result()
        page_results = f_fts.result()

    all_page_ids = list(dict.fromkeys(
        [r["page_id"] for r in child_results if r.get("page_id")] +
        [p["id"] for p in page_results]
    ))
    page_cache = get_pages_by_ids(all_page_ids)

    chunks: list[RetrievedChunk] = []
    seen_parents: set[str] = set()

    for result in child_results:
        parent_id = result.get("parent_id")
        page_id = result.get("page_id")
        page = page_cache.get(page_id) if page_id else None

        if parent_id and parent_id not in seen_parents:
            parent = parents.get(parent_id)
            if parent:
                seen_parents.add(parent_id)
                chunks.append(RetrievedChunk(
                    content=parent["content"],
                    score=float(result.get("score") or 0),
                    page_id=page_id,
                    page_title=page.get("title") if page else None,
                    source_id=page.get("source_id") if page else None,
                    source_type=page.get("source_type") if page else None,
                    url=page.get("url") if page else None,
                    retrieval_type="vector",
                ))
        elif not parent_id:
            chunks.append(RetrievedChunk(
                content=result["content"],
                score=float(result.get("score") or 0),
                page_id=page_id,
                page_title=page.get("title") if page else None,
                source_id=page.get("source_id") if page else None,
                source_type=page.get("source_type") if page else None,
                url=page.get("url") if page else None,
                retrieval_type="vector",
            ))

    seen_fts: set[str] = set()
    for page in page_results:
        pid = page["id"]
        if pid in seen_fts:
            continue
        seen_fts.add(pid)
        page_meta = page_cache.get(pid) or {}
        content = page_meta.get("content", "")
        if not content:
            continue
        chunks.append(RetrievedChunk(
            content=content,
            score=0.0,
            page_id=pid,
            page_title=page.get("title"),
            source_id=page_meta.get("source_id"),
            source_type=page_meta.get("source_type"),
            url=page_meta.get("url"),
            retrieval_type="fts",
        ))

    return chunks


def _build_result(
    prepared: dict,
    raw_answer: str,
    response_mode: str,
    source_id: str | None,
    debug: bool,
) -> dict:
    """Shared post-processing: citation extraction, token stats, debug path."""
    use_index = prepared["use_index"] if "use_index" in prepared else True
    numbered_sources = prepared["numbered_sources"]
    child_results = prepared["child_results"]
    page_cache = prepared["page_cache"]
    page_results = prepared["page_results"]
    graph_results = prepared["graph_results"]
    rag_tokens = prepared["rag_tokens"]
    page_context = prepared["page_context"]
    graph_context = prepared.get("graph_context", "")

    if use_index:
        answer, citations = _extract_cited_sources(raw_answer, numbered_sources)
    else:
        answer, citations = raw_answer.strip(), []

    page_context_tokens = len(page_context) // 4
    graph_context_tokens = len(graph_context) // 4
    context_tokens_used = rag_tokens + page_context_tokens + graph_context_tokens
    if use_index:
        db_stats = _get_token_stats_cached(source_id)
        full_content_tokens = int(db_stats.get("full_content_tokens") or 0)
        saved_tokens = max(0, full_content_tokens - rag_tokens)
        savings_pct = round(saved_tokens / full_content_tokens * 100) if full_content_tokens else 0
    else:
        full_content_tokens = saved_tokens = 0
        savings_pct = None

    result: dict = {
        "answer": answer,
        "use_index": use_index,
        "token_stats": {
            "context_tokens_used": context_tokens_used,
            "full_content_tokens": full_content_tokens,
            "saved_tokens": saved_tokens,
            "savings_pct": savings_pct,
        },
    }

    if response_mode in ("with_citations", "full"):
        result["citations"] = citations

    if response_mode in ("with_chunks", "full"):
        result["chunks"] = [
            {"content": c["content"], "score": c.get("score"), "page_id": c.get("page_id")}
            for c in child_results
        ]

    if debug:
        vector_debug = []
        for r in child_results:
            pid = r.get("page_id")
            page_title = (page_cache.get(pid) or {}).get("title", pid or "unknown")
            vector_debug.append({
                "score": round(float(r.get("score") or 0), 3),
                "page_title": page_title,
                "preview": (r["content"][:120].replace("\n", " ")).strip(),
            })
        result["retrieval_path"] = {
            "vector_chunks": vector_debug,
            "fts_pages": [
                {"title": p["title"], "source_type": p.get("source_type", "")}
                for p in page_results
            ],
            "graph_triples": graph_results,
            "token_breakdown": {
                "vector_tokens": rag_tokens,
                "fts_tokens": page_context_tokens,
                "graph_tokens": graph_context_tokens,
                "full_db_tokens": full_content_tokens,
            },
        }

    return result


def query(
    question: str,
    response_mode: str = "with_citations",  # answer_only | with_citations | with_chunks | full
    history: list[dict] | None = None,      # [{"role": "user"|"assistant", "content": str}, ...]
    source_id: str | None = None,           # limit retrieval to a specific source
    debug: bool = False,                    # include retrieval_path in result
    use_index: bool = True,                 # False = use raw_context instead of retrieval
    raw_context: str | None = None,         # pre-loaded document text for use_index=False
    use_fts: bool = True,                   # False = skip the PageIndex/FTS path (ablation)
    use_graph: bool = True,                 # False = skip the entity graph path (ablation)
) -> dict:
    """
    Hybrid retrieval across all three indexes, then synthesize with OpenAI.
    response_mode controls what is returned:
      - answer_only: just the answer string
      - with_citations: answer + source page citations (filtered to sources the LLM used)
      - with_chunks: answer + raw retrieved chunks with scores
      - full: all of the above

    Raises :class:`knowa.exceptions.EmbeddingMismatchError` before querying
    when the runtime embedder config differs from the stored index
    (skipped when use_index=False, which runs no vector search).
    """
    if use_index:
        validate_embedding_compat(None)
        align_empty_index_column(runtime_embedder_info(None)[2])
    prepared = _prepare_query(
        question, history, source_id, use_index, raw_context,
        use_fts=use_fts, use_graph=use_graph,
    )
    prepared["use_index"] = use_index

    response = _get_client().chat.completions.create(
        model=settings.openai_model,
        messages=prepared["messages"],
    )
    raw_answer = response.choices[0].message.content or ""

    return _build_result(prepared, raw_answer, response_mode, source_id, debug)


def stream_query(
    question: str,
    response_mode: str = "with_citations",
    history: list[dict] | None = None,
    source_id: str | None = None,
    debug: bool = False,
    use_index: bool = True,
    raw_context: str | None = None,
    use_fts: bool = True,
    use_graph: bool = True,
) -> Iterator[str | dict]:
    """
    Streaming version of query(). Yields:
    - str: answer tokens as they arrive; the 'Sources: N' suffix is held back
    - dict: final metadata event (always last), identified by {"_final": True}
             contains answer, citations, token_stats, and optionally retrieval_path

    Raises :class:`knowa.exceptions.EmbeddingMismatchError` immediately (before
    returning the iterator) when the runtime embedder config differs from the
    stored index (skipped when use_index=False, which runs no vector search).
    """
    if use_index:
        validate_embedding_compat(None)
        align_empty_index_column(runtime_embedder_info(None)[2])
    return _stream_query_inner(
        question, response_mode, history, source_id, debug,
        use_index, raw_context, use_fts, use_graph,
    )


def _stream_query_inner(
    question: str,
    response_mode: str = "with_citations",
    history: list[dict] | None = None,
    source_id: str | None = None,
    debug: bool = False,
    use_index: bool = True,
    raw_context: str | None = None,
    use_fts: bool = True,
    use_graph: bool = True,
) -> Iterator[str | dict]:
    """Generator behind stream_query(). Validation happens in the wrapper so a
    mismatch raises eagerly on call instead of on first iteration."""
    prepared = _prepare_query(
        question, history, source_id, use_index, raw_context,
        use_fts=use_fts, use_graph=use_graph,
    )
    prepared["use_index"] = use_index

    stream = _get_client().chat.completions.create(
        model=settings.openai_model,
        messages=prepared["messages"],
        stream=True,
    )

    accumulated: list[str] = []
    pending = ""
    sources_started = False

    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        if not delta:
            continue
        accumulated.append(delta)
        if sources_started:
            continue
        pending += delta
        m = _SOURCES_PATTERN.search(pending)
        if m:
            sources_started = True
            before = pending[:m.start()].rstrip()
            if before:
                yield before
        else:
            if len(pending) > _TAIL_SIZE:
                to_yield = pending[:-_TAIL_SIZE]
                yield to_yield
                pending = pending[-_TAIL_SIZE:]

    if not sources_started and pending:
        yield pending

    raw_answer = "".join(accumulated)
    result = _build_result(prepared, raw_answer, response_mode, source_id, debug)
    result["_final"] = True
    yield result
