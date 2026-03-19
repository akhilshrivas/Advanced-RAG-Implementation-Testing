"""Re-ranking module for improving retrieval result quality."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

from .hybrid_retriever import HybridRetrievalResult


@dataclass
class RerankedResult:
    """Result after re-ranking."""

    chunk_id: str
    source: str
    text: str
    original_score: float
    rerank_score: float
    rank: int


class CrossEncoderReranker:
    """Re-ranker using a cross-encoder model for better relevance scoring."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 5,
    ) -> None:
        """Initialize the cross-encoder reranker.

        Args:
            model_name: Name of the cross-encoder model.
            top_k: Number of results to keep after re-ranking.
        """
        self._model_name = model_name
        self._model: CrossEncoder | None = None
        self.top_k = top_k

    @property
    def model(self) -> CrossEncoder:
        """Lazy load the model."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)
        return self._model

    def rerank(
        self,
        query: str,
        results: list[HybridRetrievalResult],
    ) -> list[RerankedResult]:
        """Re-rank retrieval results using cross-encoder.

        Args:
            query: Original query.
            results: List of hybrid retrieval results.

        Returns:
            Re-ranked results sorted by cross-encoder scores.
        """
        if not results:
            return []

        # Prepare pairs for cross-encoder
        pairs = [[query, result.text] for result in results]

        # Get cross-encoder scores
        scores = self.model.predict(pairs)

        # Create reranked results
        reranked: list[RerankedResult] = []
        for i, result in enumerate(results):
            reranked.append(
                RerankedResult(
                    chunk_id=result.chunk_id,
                    source=result.source,
                    text=result.text,
                    original_score=result.combined_score,
                    rerank_score=float(scores[i]),
                    rank=0,  # Will be set after sorting
                )
            )

        # Sort by rerank score
        reranked.sort(key=lambda x: x.rerank_score, reverse=True)

        # Set ranks and return top_k
        final_results: list[RerankedResult] = []
        for i, result in enumerate(reranked[: self.top_k]):
            result.rank = i + 1
            final_results.append(result)

        return final_results


class MaximalMarginalRelevanceReranker:
    """Re-ranker using Maximal Marginal Relevance (MMR) for diversity."""

    def __init__(
        self,
        lambda_param: float = 0.5,
        top_k: int = 5,
    ) -> None:
        """Initialize MMR reranker.

        Args:
            lambda_param: Balance between relevance (1) and diversity (0).
            top_k: Number of results to keep after re-ranking.
        """
        self.lambda_param = lambda_param
        self.top_k = top_k

    def rerank(
        self,
        query: str,
        results: list[HybridRetrievalResult],
        embedding_model: "EmbeddingModel" | None = None,
    ) -> list[RerankedResult]:
        """Re-rank results using MMR for diversity.

        Args:
            query: Original query.
            results: List of hybrid retrieval results.
            embedding_model: Model for computing embeddings.

        Returns:
            Re-ranked results with diversity consideration.
        """
        if not results:
            return []

        if embedding_model is None:
            from .embeddings import EmbeddingModel

            embedding_model = EmbeddingModel()

        # Get embeddings for query and documents
        query_embedding = embedding_model.encode_query(query)
        doc_embeddings = embedding_model.encode_documents([r.text for r in results])

        # Compute query-document similarities
        query_similarities = doc_embeddings @ query_embedding

        # MMR algorithm
        selected: list[int] = []
        remaining = list(range(len(results)))

        # Select first item (highest query similarity)
        if remaining:
            first_idx = remaining[np.argmax(query_similarities)]
            selected.append(first_idx)
            remaining.remove(first_idx)

        # Select remaining items using MMR
        while len(selected) < min(self.top_k, len(results)) and remaining:
            best_mmr_score = -float("inf")
            best_idx = None

            for idx in remaining:
                # Relevance to query
                relevance = query_similarities[idx]

                # Similarity to already selected items
                if selected:
                    max_sim_to_selected = max(
                        doc_embeddings[idx] @ doc_embeddings[sel_idx]
                        for sel_idx in selected
                    )
                else:
                    max_sim_to_selected = 0

                # MMR score
                mmr_score = (
                    self.lambda_param * relevance
                    - (1 - self.lambda_param) * max_sim_to_selected
                )

                if mmr_score > best_mmr_score:
                    best_mmr_score = mmr_score
                    best_idx = idx

            if best_idx is not None:
                selected.append(best_idx)
                remaining.remove(best_idx)

        # Create reranked results
        reranked: list[RerankedResult] = []
        for rank, idx in enumerate(selected):
            result = results[idx]
            reranked.append(
                RerankedResult(
                    chunk_id=result.chunk_id,
                    source=result.source,
                    text=result.text,
                    original_score=result.combined_score,
                    rerank_score=float(query_similarities[idx]),
                    rank=rank + 1,
                )
            )

        return reranked


class EnsembleReranker:
    """Ensemble reranker combining multiple strategies."""

    def __init__(
        self,
        cross_encoder_top_k: int = 10,
        mmr_top_k: int = 5,
        mmr_lambda: float = 0.3,
    ) -> None:
        """Initialize ensemble reranker.

        Args:
            cross_encoder_top_k: Number of results from cross-encoder.
            mmr_top_k: Final number of results after MMR.
            mmr_lambda: MMR lambda parameter.
        """
        self.cross_encoder = CrossEncoderReranker(top_k=cross_encoder_top_k)
        self.mmr_reranker = MaximalMarginalRelevanceReranker(
            lambda_param=mmr_lambda,
            top_k=mmr_top_k,
        )

    def rerank(
        self,
        query: str,
        results: list[HybridRetrievalResult],
    ) -> list[RerankedResult]:
        """Re-rank using cross-encoder then MMR for diversity.

        Args:
            query: Original query.
            results: List of hybrid retrieval results.

        Returns:
            Final re-ranked results.
        """
        # First pass: Cross-encoder for relevance
        ce_results = self.cross_encoder.rerank(query, results)

        # Convert back to HybridRetrievalResult for MMR
        hybrid_results: list[HybridRetrievalResult] = []
        for r in ce_results:
            hybrid_results.append(
                HybridRetrievalResult(
                    chunk_id=r.chunk_id,
                    source=r.source,
                    text=r.text,
                    keyword_score=0.0,
                    vector_score=0.0,
                    combined_score=r.rerank_score,
                )
            )

        # Second pass: MMR for diversity
        final_results = self.mmr_reranker.rerank(query, hybrid_results)

        return final_results
