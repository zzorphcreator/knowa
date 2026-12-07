from __future__ import annotations

import os

from knowa.embedders.base import Embedder
from knowa.retrieval.types import RetrievedChunk


class KnowledgeBase:
    """
    Library interface for Knowa.

    Index local directories, retrieve relevant chunks, and inject the formatted
    context into your own LLM calls.

    Usage::

        kb = KnowledgeBase()
        kb.index("/path/to/docs")
        context = kb.get_context("What is our refund policy?")
        # pass context to your LLM of choice

    With a custom embedder::

        from knowa.embedders.sentence_transformers import SentenceTransformerEmbedder
        kb = KnowledgeBase(embedder=SentenceTransformerEmbedder())
        kb.index("/path/to/docs")   # indexed with ST embeddings
        context = kb.get_context("...")  # retrieved with same ST embedder

    The embedder (model and dimensions) used for the first index run is recorded in
    the database. index(), retrieve() and get_context() raise
    :class:`knowa.EmbeddingMismatchError` if a different embedder is used later;
    switch embedders with ``index(path, full=True)``.
    """

    def __init__(
        self,
        database_url: str | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        if database_url:
            os.environ.setdefault("DATABASE_URL", database_url)

        from knowa.embedders.openai import OpenAIEmbedder
        self._embedder: Embedder = embedder or OpenAIEmbedder()

    def index(
        self,
        source_path: str,
        label: str | None = None,
        full: bool = False,
    ) -> dict:
        """
        Index a local directory.

        Args:
            source_path: Absolute path to the directory to index.
            label: Optional friendly name for the source.
            full: Force a full rebuild even if a prior sync exists. Also the way to
                switch embedders: all stored vectors are cleared and every source
                re-embeds on its next sync.

        Returns:
            Stats dict with keys ``indexed``, ``deleted``, ``errors``, ``full_rebuild``.

        Raises:
            EmbeddingMismatchError: ``full=False`` and the embedder differs from the
                index's. Raised before anything is written.
        """
        from knowa.connectors.local import LocalDirectoryConnector
        from knowa.indexing.pipeline import run_full_rebuild, run_incremental_sync
        from knowa.storage.db import run_migrations

        run_migrations()
        source = LocalDirectoryConnector(source_path)
        if full:
            return run_full_rebuild(source, label=label, embedder=self._embedder)
        return run_incremental_sync(source, label=label, embedder=self._embedder)

    def retrieve(
        self,
        question: str,
        source_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """
        Run hybrid retrieval (vector + FTS) and return structured chunks.

        Args:
            question: The question or query string.
            source_id: Optional source path or label to scope results.

        Returns:
            List of :class:`RetrievedChunk` objects, vector results first.

        Raises:
            EmbeddingMismatchError: the embedder differs from the index's.
        """
        from knowa.retrieval.hybrid import retrieve as _retrieve
        from knowa.storage.sync_store import resolve_source_id

        resolved = resolve_source_id(source_id) if source_id else None
        return _retrieve(question, embedder=self._embedder, source_id=resolved)

    def format_context(self, chunks: list[RetrievedChunk]) -> str:
        """
        Format retrieved chunks into a single context string for LLM injection.

        Chunks are separated by ``---`` dividers.
        """
        if not chunks:
            return ""
        parts = []
        for chunk in chunks:
            header = f"[{chunk.page_title or chunk.page_id or 'Document'}]"
            parts.append(f"{header}\n{chunk.content}")
        return "\n\n---\n\n".join(parts)

    def get_context(
        self,
        question: str,
        source_id: str | None = None,
    ) -> str:
        """
        Retrieve and format context in one step. Also appends entity relationships
        from the graph index when available.

        Args:
            question: The question or query string.
            source_id: Optional source path or label to scope results.

        Returns:
            A formatted string ready to inject into an LLM prompt.
        """
        from knowa.retrieval.hybrid import _extract_search_terms, _format_graph
        from knowa.storage.graph_backend import get_graph_backend
        from knowa.storage.sync_store import resolve_source_id
        from knowa.config import settings

        chunks = self.retrieve(question, source_id=source_id)
        context = self.format_context(chunks)

        resolved = resolve_source_id(source_id) if source_id else None
        search_terms = _extract_search_terms(question)
        try:
            graph_results = get_graph_backend().search_many(
                search_terms[:6], settings.top_k_graph, resolved
            )
        except Exception:
            graph_results = []

        if graph_results:
            graph_text = _format_graph(graph_results)
            context = context + "\n\n---\n\n### Entity Relationships\n" + graph_text

        return context
