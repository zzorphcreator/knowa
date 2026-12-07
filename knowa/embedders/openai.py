from __future__ import annotations

from openai import OpenAI


class OpenAIEmbedder:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
        batch_size: int = 100,
    ) -> None:
        from knowa.config import settings

        self._api_key = api_key or settings.openai_api_key
        self._model = model or settings.openai_embedding_model
        self.dimensions = dimensions if dimensions is not None else settings.embedding_dimensions
        self._batch_size = batch_size
        self._client: OpenAI | None = None

    @property
    def model_name(self) -> str:
        """Embedding model id, e.g. 'text-embedding-3-small'."""
        return self._model

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            response = client.embeddings.create(
                model=self._model,
                input=batch,
                dimensions=self.dimensions,
            )
            all_embeddings.extend([e.embedding for e in response.data])
        return all_embeddings
