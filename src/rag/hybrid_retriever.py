"""Hybrid retriever combining keyword (BM25) and vector (FAISS) search."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import DocumentChunk
from .embeddings import EmbeddingModel, cosine_similarity

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(slots=True)
class HybridRetrievalResult:
    """Result from hybrid retrieval with scores from both methods."""

    chunk_id: str
    source: str
    text: str
    keyword_score: float
    vector_score: float
    combined_score: float


class HybridIndex:
    """Index supporting both BM25 and FAISS vector search."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        """Build the hybrid index.

        Args:
            chunks: List of document chunks to index.
            embedding_model: Optional embedding model (created if not provided).
        """
        self.chunks = chunks
        self.embedding_model = embedding_model or EmbeddingModel()

        # Build BM25 index
        self._bm25_index = self._build_bm25_index()

        # Build FAISS index
        self._faiss_index: faiss.IndexFlatIP | None = None
        self._chunk_embeddings: np.ndarray | None = None
        self._build_faiss_index()

    def _build_bm25_index(self) -> BM25Okapi:
        """Build BM25 index from chunks."""
        # Tokenize each chunk (simple whitespace + lowercase tokenization)
        tokenized_docs = [chunk.text.lower().split() for chunk in self.chunks]
        return BM25Okapi(tokenized_docs)

    def _build_faiss_index(self) -> None:
        """Build FAISS index from chunk embeddings."""
        if not self.chunks:
            return

        # Generate embeddings for all chunks
        texts = [chunk.text for chunk in self.chunks]
        embeddings = self.embedding_model.encode_documents(texts)

        # Store embeddings
        self._chunk_embeddings = embeddings.astype("float32")

        # Build FAISS index (Inner Product = Cosine Similarity for normalized vectors)
        dimension = self._chunk_embeddings.shape[1]
        self._faiss_index = faiss.IndexFlatIP(dimension)
        self._faiss_index.add(self._chunk_embeddings)

    def search(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.5,
        k_factor: int = 10,
    ) -> list[HybridRetrievalResult]:
        """Search using hybrid approach (BM25 + FAISS).

        Args:
            query: Search query.
            top_k: Number of final results to return.
            alpha: Weight for vector search (1-alpha for keyword search).
            k_factor: Number of intermediate results from each method.

        Returns:
            List of hybrid retrieval results with combined scores.
        """
        # Get BM25 scores
        bm25_scores = self._bm25_search(query, k=k_factor)

        # Get FAISS scores
        faiss_scores = self._faiss_search(query, k=k_factor)

        # Normalize scores to [0, 1] range
        bm25_normalized = self._normalize_scores(bm25_scores)
        faiss_normalized = self._normalize_scores(faiss_scores)

        # Combine scores using Reciprocal Rank Fusion (RRF) or weighted sum
        combined_scores = self._combine_scores(
            bm25_normalized, faiss_normalized, alpha=alpha
        )

        # Sort by combined score and return top_k
        sorted_indices = np.argsort(combined_scores)[::-1]

        results: list[HybridRetrievalResult] = []
        for idx in sorted_indices[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                HybridRetrievalResult(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    text=chunk.text,
                    keyword_score=bm25_normalized.get(idx, 0.0),
                    vector_score=faiss_normalized.get(idx, 0.0),
                    combined_score=combined_scores[idx],
                )
            )

        return results

    def _bm25_search(self, query: str, k: int) -> dict[int, float]:
        """Search using BM25.

        Args:
            query: Search query.
            k: Number of results to consider.

        Returns:
            Dictionary mapping chunk indices to BM25 scores.
        """
        query_tokens = query.lower().split()
        scores = self._bm25_index.get_scores(query_tokens)

        # Return all scores (we'll filter later)
        return {i: float(score) for i, score in enumerate(scores) if score > 0}

    def _faiss_search(self, query: str, k: int) -> dict[int, float]:
        """Search using FAISS.

        Args:
            query: Search query.
            k: Number of results to return.

        Returns:
            Dictionary mapping chunk indices to FAISS scores.
        """
        if self._faiss_index is None or self._chunk_embeddings is None:
            return {}

        # Encode query
        query_embedding = self.embedding_model.encode_query(query)
        query_embedding = query_embedding.reshape(1, -1).astype("float32")

        # Search
        k = min(k, len(self.chunks))
        scores, indices = self._faiss_index.search(query_embedding, k)

        return {int(idx): float(score) for idx, score in zip(indices[0], scores[0]) if score > 0}

    @staticmethod
    def _normalize_scores(scores: dict[int, float]) -> dict[int, float]:
        """Normalize scores to [0, 1] range using min-max normalization."""
        if not scores:
            return {}

        values = list(scores.values())
        min_val = min(values)
        max_val = max(values)

        if max_val == min_val:
            return {k: 0.5 for k in scores}  # All equal

        return {k: (v - min_val) / (max_val - min_val) for k, v in scores.items()}

    @staticmethod
    def _combine_scores(
        bm25_scores: dict[int, float],
        faiss_scores: dict[int, float],
        alpha: float = 0.5,
    ) -> np.ndarray:
        """Combine BM25 and FAISS scores using weighted sum.

        Args:
            bm25_scores: Normalized BM25 scores.
            faiss_scores: Normalized FAISS scores.
            alpha: Weight for FAISS scores.

        Returns:
            Array of combined scores.
        """
        # Get all unique indices
        all_indices = set(bm25_scores.keys()) | set(faiss_scores.keys())
        n = max(all_indices) + 1 if all_indices else 0

        combined = np.zeros(n)
        for idx in all_indices:
            bm25_score = bm25_scores.get(idx, 0.0)
            faiss_score = faiss_scores.get(idx, 0.0)
            combined[idx] = (1 - alpha) * bm25_score + alpha * faiss_score

        return combined


@dataclass
class RetrievalStrategy:
    """Configuration for retrieval strategy."""

    method: str = "hybrid"  # "keyword", "vector", or "hybrid"
    alpha: float = 0.5  # Weight for vector search in hybrid mode
    top_k: int = 5
    k_factor: int = 10  # Intermediate results for hybrid search


class AdvancedRetriever:
    """Advanced retriever supporting multiple retrieval strategies."""

    def __init__(
        self,
        index: HybridIndex,
        strategy: RetrievalStrategy | None = None,
    ) -> None:
        """Initialize the retriever.

        Args:
            index: Hybrid index to search.
            strategy: Retrieval strategy configuration.
        """
        self.index = index
        self.strategy = strategy or RetrievalStrategy()

    def retrieve(
        self,
        query: str,
        strategy: RetrievalStrategy | None = None,
    ) -> list[HybridRetrievalResult]:
        """Retrieve relevant chunks.

        Args:
            query: Search query.
            strategy: Optional strategy override.

        Returns:
            List of retrieval results.
        """
        strat = strategy or self.strategy

        if strat.method == "keyword":
            # BM25 only
            results = self.index.search(query, top_k=strat.top_k, alpha=0.0)
        elif strat.method == "vector":
            # FAISS only
            results = self.index.search(query, top_k=strat.top_k, alpha=1.0)
        else:
            # Hybrid
            results = self.index.search(
                query,
                top_k=strat.top_k,
                alpha=strat.alpha,
                k_factor=strat.k_factor,
            )

        return results
