from openai import OpenAI
from knowa.config import settings

_client: OpenAI | None = None
_embed_cache: dict[str, list[float]] = {}
_CACHE_MAX = 256


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


def embed_texts(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    """Embed a list of texts using text-embedding-3-small. Returns vectors."""
    if not texts:
        return []

    client = _get_client()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            model=settings.openai_embedding_model,
            input=batch,
            dimensions=settings.embedding_dimensions,
        )
        all_embeddings.extend([e.embedding for e in response.data])

    return all_embeddings


def embed_query(text: str) -> list[float]:
    if text in _embed_cache:
        return _embed_cache[text]
    vec = embed_texts([text])[0]
    if len(_embed_cache) >= _CACHE_MAX:
        _embed_cache.pop(next(iter(_embed_cache)))
    _embed_cache[text] = vec
    return vec
