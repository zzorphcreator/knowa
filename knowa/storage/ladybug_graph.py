from contextlib import contextmanager

from knowa.indexing.graph_extractor import GraphEdge, GraphNode
from knowa.storage.graph_backend import GraphBackend


class LadybugGraphBackend(GraphBackend):
    """
    Embedded LadybugDB graph backend.

    Opens and closes the database around every operation so the file lock is
    held only for the duration of each call. This allows the CLI and the API
    server (or any two processes) to take turns without one permanently
    blocking the other.
    """

    def __init__(self) -> None:
        import ladybug
        from knowa.config import settings
        self._ladybug = ladybug
        self._path = settings.ladybug_path
        with self._session() as conn:
            self._ensure_schema(conn)

    @contextmanager
    def _session(self):
        """Yield a fresh Connection; release the file lock on exit."""
        db = self._ladybug.Database(self._path)
        conn = self._ladybug.Connection(db)
        try:
            yield conn
        finally:
            # Explicit close rather than relying on refcount timing to drop
            # the file lock.
            conn.close()
            db.close()

    def _ensure_schema(self, conn) -> None:
        conn.execute(
            "CREATE NODE TABLE IF NOT EXISTS Entity("
            "id STRING, page_id STRING, source_id STRING, "
            "label STRING, entity_type STRING, PRIMARY KEY(id))"
        )
        conn.execute(
            "CREATE REL TABLE IF NOT EXISTS RELATED("
            "FROM Entity TO Entity, id STRING, relation STRING, page_id STRING)"
        )

    def upsert(self, nodes: list[GraphNode], edges: list[GraphEdge]) -> None:
        with self._session() as conn:
            for node in nodes:
                conn.execute(
                    "MERGE (n:Entity {id: $id}) "
                    "SET n.label = $label, n.entity_type = $entity_type, "
                    "n.page_id = $page_id, n.source_id = $source_id",
                    parameters={
                        "id": node.id, "label": node.label,
                        "entity_type": node.entity_type, "page_id": node.page_id,
                        "source_id": node.source_id,
                    },
                )
            for edge in edges:
                conn.execute(
                    "MATCH (a:Entity {id: $sid}), (b:Entity {id: $tid}) "
                    "CREATE (a)-[:RELATED {id: $id, relation: $relation, page_id: $page_id}]->(b)",
                    parameters={
                        "id": edge.id, "sid": edge.source_id, "tid": edge.target_id,
                        "relation": edge.relation, "page_id": edge.page_id,
                    },
                )

    def delete_for_page(self, page_id: str) -> None:
        with self._session() as conn:
            conn.execute(
                "MATCH (n:Entity {page_id: $page_id}) DETACH DELETE n",
                parameters={"page_id": page_id},
            )

    def search(self, query: str, limit: int = 5, source_id: str | None = None) -> list[dict]:
        q = query.lower()
        if source_id:
            cypher = (
                "MATCH (n:Entity)-[e:RELATED]->(t:Entity) "
                "WHERE (lower(n.label) CONTAINS $q OR lower(t.label) CONTAINS $q) "
                "  AND n.source_id = $source_id "
                "RETURN n.id AS id, n.label AS label, n.entity_type AS entity_type, "
                "       n.page_id AS page_id, e.relation AS relation, "
                "       t.label AS target_label, t.entity_type AS target_type "
                f"LIMIT {limit}"
            )
            params: dict = {"q": q, "source_id": source_id}
        else:
            cypher = (
                "MATCH (n:Entity)-[e:RELATED]->(t:Entity) "
                "WHERE lower(n.label) CONTAINS $q OR lower(t.label) CONTAINS $q "
                "RETURN n.id AS id, n.label AS label, n.entity_type AS entity_type, "
                "       n.page_id AS page_id, e.relation AS relation, "
                "       t.label AS target_label, t.entity_type AS target_type "
                f"LIMIT {limit}"
            )
            params = {"q": q}
        with self._session() as conn:
            result = conn.execute(cypher, parameters=params)
            rows = []
            col_names = result.get_column_names()
            while result.has_next():
                rows.append(dict(zip(col_names, result.get_next())))
            return rows

    def clear_for_source(self, source_id: str) -> None:
        with self._session() as conn:
            conn.execute(
                "MATCH (n:Entity {source_id: $source_id}) DETACH DELETE n",
                parameters={"source_id": source_id},
            )

    def clear_all(self) -> None:
        with self._session() as conn:
            conn.execute("MATCH (n:Entity) DETACH DELETE n")

    def search_many(self, terms: list[str], limit: int = 5, source_id: str | None = None) -> list[dict]:
        """All terms in one Ladybug session — avoids repeated open/close overhead."""
        if not terms:
            return []
        seen: set[tuple[str, str]] = set()
        results: list[dict] = []
        with self._session() as conn:
            for term in terms:
                q = term.lower()
                if source_id:
                    cypher = (
                        "MATCH (n:Entity)-[e:RELATED]->(t:Entity) "
                        "WHERE (lower(n.label) CONTAINS $q OR lower(t.label) CONTAINS $q) "
                        "  AND n.source_id = $source_id "
                        "RETURN n.id AS id, n.label AS label, n.entity_type AS entity_type, "
                        "       n.page_id AS page_id, e.relation AS relation, "
                        "       t.label AS target_label, t.entity_type AS target_type "
                        f"LIMIT {limit}"
                    )
                    params: dict = {"q": q, "source_id": source_id}
                else:
                    cypher = (
                        "MATCH (n:Entity)-[e:RELATED]->(t:Entity) "
                        "WHERE lower(n.label) CONTAINS $q OR lower(t.label) CONTAINS $q "
                        "RETURN n.id AS id, n.label AS label, n.entity_type AS entity_type, "
                        "       n.page_id AS page_id, e.relation AS relation, "
                        "       t.label AS target_label, t.entity_type AS target_type "
                        f"LIMIT {limit}"
                    )
                    params = {"q": q}
                result = conn.execute(cypher, parameters=params)
                col_names = result.get_column_names()
                while result.has_next():
                    row = dict(zip(col_names, result.get_next()))
                    key = (row.get("label", ""), row.get("target_label", ""))
                    if key not in seen:
                        seen.add(key)
                        results.append(row)
                if len(results) >= limit:
                    break
        return results[:limit]

    def stats(self) -> dict:
        with self._session() as conn:
            r = conn.execute("MATCH (n:Entity) RETURN count(n) AS cnt")
            nodes = r.get_next()[0] if r.has_next() else 0
            r = conn.execute("MATCH ()-[e:RELATED]->() RETURN count(e) AS cnt")
            edges = r.get_next()[0] if r.has_next() else 0
        return {"node_count": nodes, "edge_count": edges}

    def sample_entities(self, limit: int = 15) -> list[str]:
        with self._session() as conn:
            r = conn.execute(f"MATCH (n:Entity) RETURN DISTINCT n.label LIMIT {limit}")
            labels = []
            while r.has_next():
                labels.append(r.get_next()[0])
            return labels
