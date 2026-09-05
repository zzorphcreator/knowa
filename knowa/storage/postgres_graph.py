import json

from knowa.indexing.graph_extractor import GraphEdge, GraphNode
from knowa.storage.db import get_conn
from knowa.storage.graph_backend import GraphBackend


class PostgresGraphBackend(GraphBackend):
    def upsert(self, nodes: list[GraphNode], edges: list[GraphEdge]) -> None:
        node_sql = """
            INSERT INTO graph_nodes (id, page_id, label, entity_type, metadata)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                label       = EXCLUDED.label,
                entity_type = EXCLUDED.entity_type
        """
        edge_sql = """
            INSERT INTO graph_edges (id, source_id, target_id, relation, page_id, metadata)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO NOTHING
        """
        with get_conn() as conn:
            with conn.cursor() as cur:
                for node in nodes:
                    cur.execute(node_sql, (
                        node.id, node.page_id, node.label,
                        node.entity_type, json.dumps(node.metadata),
                    ))
                for edge in edges:
                    cur.execute(edge_sql, (
                        edge.id, edge.source_id, edge.target_id,
                        edge.relation, edge.page_id, json.dumps(edge.metadata),
                    ))

    def delete_for_page(self, page_id: str) -> None:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM graph_edges WHERE page_id = %s", (page_id,))
                cur.execute("DELETE FROM graph_nodes WHERE page_id = %s", (page_id,))

    def search(self, query: str, limit: int = 5, source_id: str | None = None) -> list[dict]:
        pattern = f"%{query}%"
        if source_id:
            sql = """
                SELECT n.id, n.label, n.entity_type, n.page_id,
                       e.relation, t.label AS target_label, t.entity_type AS target_type
                FROM graph_nodes n
                JOIN graph_edges e ON e.source_id = n.id
                JOIN graph_nodes t ON t.id = e.target_id
                JOIN pages p ON p.id = n.page_id
                WHERE (n.label ILIKE %s OR t.label ILIKE %s) AND p.source_id = %s
                LIMIT %s
            """
            params: tuple = (pattern, pattern, source_id, limit)
        else:
            sql = """
                SELECT n.id, n.label, n.entity_type, n.page_id,
                       e.relation, t.label AS target_label, t.entity_type AS target_type
                FROM graph_nodes n
                JOIN graph_edges e ON e.source_id = n.id
                JOIN graph_nodes t ON t.id = e.target_id
                WHERE n.label ILIKE %s OR t.label ILIKE %s
                LIMIT %s
            """
            params = (pattern, pattern, limit)
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]

    def clear_for_source(self, source_id: str) -> None:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM graph_edges WHERE page_id IN "
                    "(SELECT id FROM pages WHERE source_id = %s)",
                    (source_id,),
                )
                cur.execute(
                    "DELETE FROM graph_nodes WHERE page_id IN "
                    "(SELECT id FROM pages WHERE source_id = %s)",
                    (source_id,),
                )

    def clear_all(self) -> None:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM graph_edges")
                cur.execute("DELETE FROM graph_nodes")

    def stats(self) -> dict:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM graph_nodes")
                nodes = cur.fetchone()[0]
                cur.execute("SELECT COUNT(*) FROM graph_edges")
                edges = cur.fetchone()[0]
        return {"node_count": nodes, "edge_count": edges}

    def sample_entities(self, limit: int = 15) -> list[str]:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT DISTINCT label FROM graph_nodes LIMIT %s", (limit,))
                return [row[0] for row in cur.fetchall()]
