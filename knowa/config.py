from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # PostgreSQL
    database_url: str

    # OpenAI
    openai_api_key: str
    openai_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # Notion
    notion_api_key: str = ""

    # Confluence Cloud (optional — all four required to enable)
    confluence_base_url: str = ""
    confluence_username: str = ""
    confluence_api_token: str = ""
    confluence_space_key: str = ""

    # API
    api_key: str

    # Local directory connector
    local_docs_vision_ocr: bool = False

    # Chunking
    parent_chunk_size: int = 2048
    child_chunk_size: int = 512
    chunk_overlap: int = 50

    # Retrieval
    top_k_chunks: int = 5
    top_k_pages: int = 3
    top_k_graph: int = 5

    # spaCy NER model for graph extraction
    # Options: en_core_web_sm (default), en_core_web_trf, en_core_sci_lg, en_ner_bc5cdr_md, etc.
    spacy_model: str = "en_core_web_sm"

    # Entity extraction LLM — additive to spaCy, opt-in (leave blank to disable)
    # Supports any OpenAI-compatible provider: gpt-4o-mini, Qwen3, Kimi2, etc.
    entity_llm_model: str = ""
    entity_llm_api_key: str = ""          # falls back to openai_api_key when blank
    entity_llm_base_url: str = ""         # blank = OpenAI; set for Qwen/Kimi2 endpoints
    entity_llm_concurrency: int = 5       # max parallel LLM calls during indexing

    # Graph backend: postgres | neo4j | ladybug
    graph_backend: str = "postgres"

    # Neo4j (required when graph_backend=neo4j)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = ""

    # LadybugDB embedded graph DB path (used when graph_backend=ladybug)
    ladybug_path: str = "./ladybug_data"

settings = Settings()
