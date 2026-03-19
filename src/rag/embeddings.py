"""Embedding module for generating vector representations of text."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Wrapper around sentence-transformers for generating embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """Initialize the embedding model.

        Args:
            model_name: Name of the sentence-transformers model to use.
        """
        self._model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: str | list[str]) -> np.ndarray:
        """Generate embeddings for text(s).

        Args:
            texts: Single text or list of texts to embed.

        Returns:
            Numpy array of embeddings.
        """
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embeddings

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a query for retrieval.

        Args:
            query: The query string.

        Returns:
            Normalized embedding vector.
        """
        embedding = self.encode(query)[0]
        return self._normalize(embedding)

    def encode_documents(self, documents: list[str]) -> np.ndarray:
        """Encode multiple documents.

        Args:
            documents: List of document texts.

        Returns:
            Normalized embedding matrix.
        """
        embeddings = self.encode(documents)
        # Normalize each row
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        return embeddings / norms

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        """Normalize a vector."""
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm


def cosine_similarity(query_embedding: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between query and documents.

    Args:
        query_embedding: Normalized query embedding (1D).
        doc_embeddings: Normalized document embeddings (2D).

    Returns:
        Array of similarity scores.
    """
    return doc_embeddings @ query_embedding
