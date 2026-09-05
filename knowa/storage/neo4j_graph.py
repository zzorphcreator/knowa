from knowa.indexing.graph_extractor import GraphEdge, GraphNode
from knowa.storage.graph_backend import GraphBackend


class Neo4jGraphBackend(GraphBackend):
    def __init__(self) -> None:
        from neo4j import GraphDatabase
        from knowa.config import settings
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password),
        )
        with self._driver.session() as session:
            session.run("CREATE INDEX entity_id IF NOT EXISTS FOR (n:Entity) ON (n.id)")
            session.run("CREATE INDEX entity_source IF NOT EXISTS FOR (n:Entity) ON (n.source_id)")
            session.run("CREATE INDEX entity_page IF NOT EXISTS FOR (n:Entity) ON (n.page_id)")

    def upsert(self, nodes: list[GraphNode], edges: list[GraphEdge]) -> None:
        with self._driver.session() as session:
            for node in nodes:
                session.run(
                    "MERGE (n:Entity {id: $id}) "
                    "SET n.label = $label, n.entity_type = $entity_type, "
                    "n.page_id = $page_id, n.source_id = $source_id",
                    id=node.id, label=node.label, entity_type=node.entity_type,
                    page_id=node.page_id, source_id=node.source_id,
                )
            for edge in edges:
                session.run(
                    "MATCH (a:Entity {id: $src}), (b:Entity {id: $tgt}) "
                    "MERGE (a)-[r:RELATED {id: $id}]->(b) "
                    "SET r.relation = $relation, r.page_id = $page_id",
                    id=edge.id, src=edge.source_id, tgt=edge.target_id,
                    relation=edge.relation, page_id=edge.page_id,
                )

    def delete_for_page(self, page_id: str) -> None:
        with self._driver.session() as session:
            session.run(
                "MATCH (n:Entity {page_id: $page_id}) DETACH DELETE n",
                page_id=page_id,
            )

    def search(self, query: str, limit: int = 5, source_id: str | None = None) -> list[dict]:
        q = query.lower()
        if source_id:
            cypher = (
                "MATCH (n:Entity)-[e:RELATED]->(t:Entity) "
                "WHERE (toLower(n.label) CONTAINS $q OR toLower(t.label) CONTAINS $q) "
                "  AND n.source_id = $source_id "
                "RETURN n.id AS id, n.label AS label, n.entity_type AS entity_type, "
                "       n.page_id AS page_id, e.relation AS relation, "
                "       t.label AS target_label, t.entity_type AS target_type "
                "LIMIT $limit"
            )
            params: dict = {"q": q, "source_id": source_id, "limit": limit}
        else:
            cypher = (
                "MATCH (n:Entity)-[e:RELATED]->(t:Entity) "
                "WHERE toLower(n.label) CONTAINS $q OR toLower(t.label) CONTAINS $q "
                "RETURN n.id AS id, n.label AS label, n.entity_type AS entity_type, "
                "       n.page_id AS page_id, e.relation AS relation, "
                "       t.label AS target_label, t.entity_type AS target_type "
                "LIMIT $limit"
            )
            params = {"q": q, "limit": limit}
        with self._driver.session() as session:
            result = session.run(cypher, **params)
            return [record.data() for record in result]

    def clear_for_source(self, source_id: str) -> None:
        with self._driver.session() as session:
            session.run(
                "MATCH (n:Entity {source_id: $source_id}) DETACH DELETE n",
                source_id=source_id,
            )

    def clear_all(self) -> None:
        with self._driver.session() as session:
            session.run("MATCH (n:Entity) DETACH DELETE n")

    def search_many(self, terms: list[str], limit: int = 5, source_id: str | None = None) -> list[dict]:
        """All terms in one Neo4j session — avoids repeated session-open overhead."""
        if not terms:
            return []
        seen: set[tuple[str, str]] = set()
        results: list[dict] = []
        with self._driver.session() as session:
            for term in terms:
                q = term.lower()
                if source_id:
                    cypher = (
                        "MATCH (n:Entity)-[e:RELATED]->(t:Entity) "
                        "WHERE (toLower(n.label) CONTAINS $q OR toLower(t.label) CONTAINS $q) "
                        "  AND n.source_id = $source_id "
                        "RETURN n.id AS id, n.label AS label, n.entity_type AS entity_type, "
                        "       n.page_id AS page_id, e.relation AS relation, "
                        "       t.label AS target_label, t.entity_type AS target_type "
                        "LIMIT $limit"
                    )
                    params: dict = {"q": q, "source_id": source_id, "limit": limit}
                else:
                    cypher = (
                        "MATCH (n:Entity)-[e:RELATED]->(t:Entity) "
                        "WHERE toLower(n.label) CONTAINS $q OR toLower(t.label) CONTAINS $q "
                        "RETURN n.id AS id, n.label AS label, n.entity_type AS entity_type, "
                        "       n.page_id AS page_id, e.relation AS relation, "
                        "       t.label AS target_label, t.entity_type AS target_type "
                        "LIMIT $limit"
                    )
                    params = {"q": q, "limit": limit}
                for record in session.run(cypher, **params):
                    row = record.data()
                    key = (row.get("label", ""), row.get("target_label", ""))
                    if key not in seen:
                        seen.add(key)
                        results.append(row)
                if len(results) >= limit:
                    break
        return results[:limit]

    def stats(self) -> dict:
        with self._driver.session() as session:
            nodes = session.run("MATCH (n:Entity) RETURN count(n) AS cnt").single()["cnt"]
            edges = session.run("MATCH ()-[e:RELATED]->() RETURN count(e) AS cnt").single()["cnt"]
        return {"node_count": nodes, "edge_count": edges}

    def sample_entities(self, limit: int = 15) -> list[str]:
        with self._driver.session() as session:
            result = session.run(
                "MATCH (n:Entity) RETURN DISTINCT n.label AS label LIMIT $limit",
                limit=limit,
            )
            return [record["label"] for record in result]
