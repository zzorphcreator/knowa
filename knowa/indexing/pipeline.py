import logging
from collections.abc import Callable
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from knowa.config import settings
from knowa.connectors.base import WikiPage, WikiSource
from knowa.embedders.base import Embedder
from knowa.indexing.chunker import chunk_page
from knowa.indexing.embedder import embed_texts
from knowa.indexing.graph_extractor import extract_graph, extract_graph_llm
from knowa.storage.chunk_store import delete_chunks_for_page, upsert_chunks
from knowa.storage.db import adjust_embedding_column
from knowa.storage.graph_backend import get_graph_backend
from knowa.storage.index_metadata import (
    align_empty_index_column,
    record_runtime_metadata,
    runtime_embedder_info,
    validate_embedding_compat,
)
from knowa.storage.page_store import delete_page, upsert_page
from knowa.storage.sync_store import get_last_synced, set_last_synced

logger = logging.getLogger(__name__)


def _default_embedder() -> Embedder:
    from knowa.embedders.openai import OpenAIEmbedder
    return OpenAIEmbedder()


def _index_page(page: WikiPage, embedder: Embedder | None = None) -> None:
    """Index a single page: upsert page, chunks+embeddings, graph."""
    upsert_page(page)

    # Rebuild chunks and graph from scratch for this page
    delete_chunks_for_page(page.id)
    get_graph_backend().delete_for_page(page.id)

    chunks = chunk_page(page.id, page.content)
    if chunks:
        child_chunks = [c for c in chunks if c.chunk_type == "child"]
        parent_chunks = [c for c in chunks if c.chunk_type == "parent"]

        # Only embed child chunks (queried via vector search)
        child_texts = [c.content for c in child_chunks]
        if embedder is not None:
            child_embeddings = embedder.embed(child_texts)
        else:
            child_embeddings = embed_texts(child_texts)

        # Parent chunks are fetched by id, never by similarity, so they get no
        # vector. Storing a zero vector here put 224 identical rows into the
        # ivfflat index alongside the children and starved every probe.
        parent_embeddings: list[list[float] | None] = [None] * len(parent_chunks)

        all_chunks = parent_chunks + child_chunks
        all_embeddings = parent_embeddings + child_embeddings
        upsert_chunks(all_chunks, all_embeddings)

    nodes, edges = extract_graph(page.id, page.source_id, page.content)
    if nodes:
        get_graph_backend().upsert(nodes, edges)


def _llm_graph_pass(pages: list[WikiPage], stats: dict) -> None:
    """Run LLM entity extraction concurrently across pages. No-op when disabled."""
    if not settings.entity_llm_model or not pages:
        return

    # Pre-warm singleton before threads start to avoid a race on first init
    backend = get_graph_backend()

    def _process(page: WikiPage) -> None:
        nodes, edges = extract_graph_llm(page.id, page.source_id, page.content)
        if nodes:
            backend.upsert(nodes, edges)

    with ThreadPoolExecutor(max_workers=settings.entity_llm_concurrency) as pool:
        futures = {pool.submit(_process, page): page for page in pages}
        for f in as_completed(futures):
            page = futures[f]
            try:
                f.result()
            except Exception as exc:
                logger.error("LLM graph extraction failed for page %s: %s", page.id, exc)
                stats["llm_errors"] = stats.get("llm_errors", 0) + 1


def run_incremental_sync(
    source: WikiSource,
    progress_callback: Callable[[str, int], None] | None = None,
    label: str | None = None,
    embedder: Embedder | None = None,
    workers: int = 1,
    worker_status_callback: Callable[[int, str | None], None] | None = None,
    _skip_validation: bool = False,
) -> dict:
    """Sync only pages changed since last run. Returns stats.

    Raises :class:`knowa.exceptions.EmbeddingMismatchError` before writing any
    chunks when the runtime ``(model_name, dimensions)`` differs from the
    stored index configuration. Recover with ``run_full_rebuild()``.
    """
    _embedder = embedder or _default_embedder()
    if not _skip_validation:
        validate_embedding_compat(_embedder)
        align_empty_index_column(runtime_embedder_info(_embedder)[2])
    last_synced = get_last_synced(source.source_id)
    started_at = datetime.now(timezone.utc)

    stats = {"indexed": 0, "deleted": 0, "errors": 0, "full_rebuild": last_synced is None}

    if last_synced is None:
        logger.info("No prior sync found — running full index for %s", source.source_id)
    else:
        logger.info("Incremental sync for %s since %s", source.source_id, last_synced)

    indexed_pages: list[WikiPage] = []
    if workers <= 1:
        pages = source.fetch_all_pages() if last_synced is None else source.get_changed_since(last_synced)
        for page in pages:
            try:
                _index_page(page, _embedder)
                stats["indexed"] += 1
                indexed_pages.append(page)
                logger.debug("Indexed page %s (%s)", page.id, page.title)
                if progress_callback:
                    progress_callback(page.title, stats["indexed"])
            except Exception as exc:
                logger.error("Failed to index page %s: %s", page.id, exc)
                stats["errors"] += 1
    else:
        _DONE = object()
        result_q: queue.Queue = queue.Queue()
        specs_iter = source.iter_page_specs(since=last_synced)

        if specs_iter is not None:
            # Fast path: workers each run build_page + _index_page fully in parallel.
            # Page I/O and OCR happen inside the worker threads, not a single producer.
            spec_q: queue.Queue = queue.Queue(maxsize=workers * 2)

            def _producer() -> None:
                for spec in specs_iter:
                    spec_q.put(spec)
                spec_q.put(_DONE)

            def _worker(worker_id: int) -> None:
                while True:
                    spec = spec_q.get()
                    if spec is _DONE:
                        spec_q.put(_DONE)
                        if worker_status_callback:
                            worker_status_callback(worker_id, None)
                        return
                    if worker_status_callback:
                        worker_status_callback(worker_id, getattr(spec, "name", str(spec)))
                    try:
                        page = source.build_page(spec)
                        if worker_status_callback:
                            worker_status_callback(worker_id, page.title)
                        _index_page(page, _embedder)
                        result_q.put((True, page, None))
                    except Exception as exc:
                        result_q.put((False, None, exc))
                    if worker_status_callback:
                        worker_status_callback(worker_id, None)
        else:
            # Fallback: generator runs in a producer thread; workers index only.
            page_q: queue.Queue = queue.Queue(maxsize=workers * 2)
            pages = source.fetch_all_pages() if last_synced is None else source.get_changed_since(last_synced)

            def _producer() -> None:  # type: ignore[no-redef]
                for page in pages:
                    page_q.put(page)
                page_q.put(_DONE)

            def _worker(worker_id: int) -> None:  # type: ignore[no-redef]
                while True:
                    page = page_q.get()
                    if page is _DONE:
                        page_q.put(_DONE)
                        if worker_status_callback:
                            worker_status_callback(worker_id, None)
                        return
                    if worker_status_callback:
                        worker_status_callback(worker_id, page.title)
                    try:
                        _index_page(page, _embedder)
                        result_q.put((True, page, None))
                    except Exception as exc:
                        result_q.put((False, page, exc))
                    if worker_status_callback:
                        worker_status_callback(worker_id, None)

        producer = threading.Thread(target=_producer, daemon=True)
        producer.start()
        worker_threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(workers)]
        for w in worker_threads:
            w.start()

        while any(w.is_alive() for w in worker_threads):
            try:
                ok, page, exc = result_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if ok:
                stats["indexed"] += 1
                indexed_pages.append(page)
                logger.debug("Indexed page %s (%s)", page.id, page.title)
                if progress_callback:
                    progress_callback(page.title, stats["indexed"])
            else:
                logger.error("Failed to index page: %s", exc)
                stats["errors"] += 1

        while not result_q.empty():
            ok, page, exc = result_q.get_nowait()
            if ok:
                stats["indexed"] += 1
                indexed_pages.append(page)
                if progress_callback:
                    progress_callback(page.title, stats["indexed"])
            else:
                logger.error("Failed to index page: %s", exc)
                stats["errors"] += 1

        producer.join()
        for w in worker_threads:
            w.join()

    _llm_graph_pass(indexed_pages, stats)

    # Remove deleted pages
    if last_synced:
        for page_id in source.get_deleted_since(last_synced):
            try:
                delete_page(page_id)
                stats["deleted"] += 1
            except Exception as exc:
                logger.error("Failed to delete page %s: %s", page_id, exc)
                stats["errors"] += 1

    set_last_synced(source.source_id, source.source_type, started_at, label=label)
    if not _skip_validation:
        record_runtime_metadata(_embedder)
    logger.info("Sync complete for %s: %s", source.source_id, stats)
    return stats


def run_single_page(
    source: WikiSource,
    page_id: str,
    embedder: Embedder | None = None,
) -> dict:
    """Fetch and index a page and all its sub-pages recursively. Returns stats.

    Raises :class:`knowa.exceptions.EmbeddingMismatchError` before writing any
    chunks when the runtime embedder config differs from the stored index.
    """
    _embedder = embedder or _default_embedder()
    validate_embedding_compat(_embedder)
    align_empty_index_column(runtime_embedder_info(_embedder)[2])
    stats: dict = {"indexed": 0, "errors": 0}
    indexed_pages: list[WikiPage] = []
    for page in source.fetch_page_recursive(page_id):
        try:
            _index_page(page, _embedder)
            stats["indexed"] += 1
            indexed_pages.append(page)
            logger.info("Indexed page %s (%s)", page.id, page.title)
        except Exception as exc:
            logger.error("Failed to index page %s: %s", page.id, exc)
            stats["errors"] += 1
    _llm_graph_pass(indexed_pages, stats)
    record_runtime_metadata(_embedder)
    return stats


def run_full_rebuild(
    source: WikiSource,
    progress_callback: Callable[[str, int], None] | None = None,
    label: str | None = None,
    embedder: Embedder | None = None,
    workers: int = 1,
    worker_status_callback: Callable[[int, str | None], None] | None = None,
) -> dict:
    """Force a full re-index regardless of last sync time.

    The full rebuild is the recovery path for an
    :class:`knowa.exceptions.EmbeddingMismatchError`: callers pass ``full``
    explicitly (CLI ``--full`` with a confirmation prompt, API
    ``?full=true``, library ``full=True``), which counts as the user's
    confirmation to discard and regenerate embeddings. The ``vector(N)``
    column is resized when needed and the stored metadata is overwritten on
    completion (superseded rows are retained for audit).
    """
    _embedder = embedder or _default_embedder()
    _, _, _dims = runtime_embedder_info(_embedder)
    if adjust_embedding_column(_dims):
        logger.warning(
            "Full rebuild of %s resized chunks.embedding and cleared ALL stored "
            "embeddings — re-index every other source afterwards.",
            source.source_id,
        )
    from knowa.storage.db import get_conn
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM sync_state WHERE source_id = %s", (source.source_id,))
    stats = run_incremental_sync(
        source,
        progress_callback=progress_callback,
        label=label,
        embedder=_embedder,
        workers=workers,
        worker_status_callback=worker_status_callback,
        _skip_validation=True,
    )
    record_runtime_metadata(_embedder)
    return stats


def clear_source(source_id: str) -> int:
    """Delete all indexed data for a source. Returns number of pages deleted."""
    get_graph_backend().clear_for_source(source_id)
    from knowa.storage.db import get_conn
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM pages WHERE source_id = %s", (source_id,))
            deleted = cur.rowcount
            cur.execute("DELETE FROM sync_state WHERE source_id = %s", (source_id,))
    return deleted


def clear_all_sources() -> int:
    """Delete all indexed data across every source. Returns total pages deleted."""
    get_graph_backend().clear_all()
    from knowa.storage.db import get_conn
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM pages")
            deleted = cur.rowcount
            cur.execute("DELETE FROM sync_state")
    return deleted
