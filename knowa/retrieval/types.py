from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    content: str
    score: float
    page_id: str | None
    page_title: str | None
    source_id: str | None
    source_type: str | None
    url: str | None
    retrieval_type: str  # "vector" | "fts"
