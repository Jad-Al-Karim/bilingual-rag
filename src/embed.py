"""Turn text into vectors, so that texts with a similar meaning are close together."""

from typing import Protocol

from src.config import EmbeddingConfig

Vector = list[float]


class Embedder(Protocol):
    """Anything that embeds text, so models can be swapped and tests need no real model.

    Queries and passages are separate, because some models need a different prefix for each.
    """

    def embed_passages(self, texts: list[str]) -> list[Vector]:
        """Return one vector for each document chunk, in the same order."""
        ...

    def embed_query(self, text: str) -> Vector:
        """Return the vector of one question."""
        ...


class SentenceTransformerEmbedder:
    """Run a model from Hugging Face on this machine, on the GPU if there is one."""

    def __init__(self, config: EmbeddingConfig) -> None:
        """Load the model. The first time, it is downloaded (about 2 GB for BGE-M3)."""
        # Imported here because it takes seconds, and most tests do not need it.
        from sentence_transformers import SentenceTransformer

        self._config = config
        self._model = SentenceTransformer(config.model, revision=config.revision)
        self.device = str(self._model.device)

    def embed_passages(self, texts: list[str]) -> list[Vector]:
        """Embed document chunks with the passage prefix."""
        return self._embed([self._config.passage_prefix + text for text in texts])

    def embed_query(self, text: str) -> Vector:
        """Embed one question with the query prefix."""
        return self._embed([self._config.query_prefix + text])[0]

    def _embed(self, texts: list[str]) -> list[Vector]:
        """Return vectors of length 1, as all three model cards do before comparing."""
        vectors = self._model.encode(texts, batch_size=self._config.batch_size, normalize_embeddings=True)
        return vectors.tolist()
