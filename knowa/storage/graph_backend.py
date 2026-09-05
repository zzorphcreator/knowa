from abc import ABC, abstractmethod

from knowa.indexing.graph_extractor import GraphEdge, GraphNode


class GraphBackend(ABC):
    @abstractmethod
    def upsert(self, nodes: list[GraphNode], edges: list[GraphEdge]) -> None: ...

    @abstractmethod
    def delete_for_page(self, page_id: str) -> None: ...

    @abstractmethod
    def search(self, query: str, limit: int = 5, source_id: str | None = None) -> list[dict]: ...

    @abstractmethod
    def clear_for_source(self, source_id: str) -> None: ...

    @abstractmethod
    def clear_all(self) -> None: ...

    @abstractmethod
    def stats(self) -> dict: ...  # {"node_count": int, "edge_count": int}

    @abstractmethod
    def sample_entities(self, limit: int = 15) -> list[str]: ...

    def search_many(self, terms: list[str], limit: int = 5, source_id: str | None = None) -> list[dict]:
        """Search for multiple terms, returning deduplicated results.

        Every term is searched, and the per-term hits are interleaved round-robin by rank:
        each term contributes its best hit before any term contributes its second. This
        keeps one high-yield term from consuming the whole limit and starving the rest.
        Default: loop over search() — backends can override to batch into one session."""
        if not terms or limit <= 0:
            return []

        per_term = [self.search(term, limit=limit, source_id=source_id) for term in terms]

        seen: set[tuple[str, str]] = set()
        results: list[dict] = []
        for rank in range(limit):
            for hits in per_term:
                if rank >= len(hits):
                    continue
                r = hits[rank]
                key = (r.get("label", ""), r.get("target_label", ""))
                if key in seen:
                    continue
                seen.add(key)
                results.append(r)
                if len(results) >= limit:
                    return results
        return results


_backend: GraphBackend | None = None


def get_graph_backend() -> GraphBackend:
    global _backend
    if _backend is None:
        from knowa.config import settings
        name = settings.graph_backend.lower()
        if name == "neo4j":
            from knowa.storage.neo4j_graph import Neo4jGraphBackend
            _backend = Neo4jGraphBackend()
        elif name == "ladybug":
            from knowa.storage.ladybug_graph import LadybugGraphBackend
            _backend = LadybugGraphBackend()
        elif name == "postgres":
            from knowa.storage.postgres_graph import PostgresGraphBackend
            _backend = PostgresGraphBackend()
        else:
            raise ValueError(
                f"Unknown GRAPH_BACKEND {settings.graph_backend!r}. "
                "Expected one of: postgres, neo4j, ladybug. "
                "Note an exported environment variable overrides .env."
            )
    return _backend
