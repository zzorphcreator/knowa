"""Library-level exceptions for Knowa."""

from __future__ import annotations


class EmbeddingMismatchError(Exception):
    """Raised when the runtime embedder config differs from the indexed data.

    The index in PostgreSQL was built with one ``(model_name, dimensions)``
    pair, but the current runtime (``.env`` / embedder argument) specifies
    another. Continuing would silently corrupt retrieval — and, for dimension
    mismatches, crash pgvector queries — so incremental indexing and all
    query paths refuse to run until the operator picks a recovery option.

    Attributes:
        db_model / db_dimensions / db_embedder: what the stored index was
            built with (``"unknown"`` for legacy indexes created before
            metadata tracking; dimensions are then detected from the
            ``chunks.embedding vector(N)`` column type).
        runtime_model / runtime_dimensions / runtime_embedder: the current
            runtime configuration.
        legacy: True when the DB side was inferred from the ``vector(N)``
            column because no ``index_metadata`` row exists.
        differing: tuple naming which of ``("model", "dimensions")`` differ.
    """

    def __init__(
        self,
        *,
        db_model: str,
        db_dimensions: int,
        db_embedder: str,
        runtime_model: str,
        runtime_dimensions: int,
        runtime_embedder: str,
        legacy: bool = False,
    ) -> None:
        self.db_model = db_model
        self.db_dimensions = db_dimensions
        self.db_embedder = db_embedder
        self.runtime_model = runtime_model
        self.runtime_dimensions = runtime_dimensions
        self.runtime_embedder = runtime_embedder
        self.legacy = legacy

        differing: list[str] = []
        if db_model != runtime_model:
            differing.append("model")
        if db_dimensions != runtime_dimensions:
            differing.append("dimensions")
        self.differing = tuple(differing)

        super().__init__(self._build_message())

    def _build_message(self) -> str:
        if self.legacy:
            db_line = (
                f"model='unknown' (legacy index created before metadata tracking; "
                f"dimensions detected from chunks.embedding vector({self.db_dimensions}))"
            )
        else:
            db_line = (
                f"model='{self.db_model}' dimensions={self.db_dimensions} "
                f"(embedder={self.db_embedder})"
            )
        runtime_line = (
            f"model='{self.runtime_model}' dimensions={self.runtime_dimensions} "
            f"(embedder={self.runtime_embedder})"
        )
        differing = ", ".join(self.differing) if self.differing else "none"

        if self.legacy or self.db_model == "unknown":
            revert_hint = (
                f"       EMBEDDING_DIMENSIONS={self.db_dimensions}\n"
                "       (the indexed model is unknown — restore the embedder you indexed with)"
            )
        else:
            revert_hint = (
                f"       OPENAI_EMBEDDING_MODEL={self.db_model}\n"
                f"       EMBEDDING_DIMENSIONS={self.db_dimensions}"
            )

        return (
            "Embedding configuration mismatch: continuing would corrupt retrieval results.\n"
            f"  Indexed in PostgreSQL : {db_line}\n"
            f"  Runtime configuration : {runtime_line}\n"
            f"  Differing: {differing}\n"
            "Fix with one of:\n"
            "  1. Revert your runtime configuration to match the index:\n"
            f"{revert_hint}\n"
            "     then retry. (For custom embedders, restore the matching code/config.)\n"
            "  2. Re-index everything with the new configuration "
            "(deletes and regenerates all stored embeddings):\n"
            "       knowa index <path> --full\n"
            "       POST /admin/rebuild?full=true\n"
            '       KnowledgeBase().index("<path>", full=True)\n'
            "     This requires your explicit confirmation: the CLI asks before proceeding,"
            " and the API/library require full=true / full=True."
        )
