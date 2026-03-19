"""RAG package with advanced retrieval and AI Agent integration."""
from __future__ import annotations

__version__ = "0.2.0"

# Original modules
from .chunking import DocumentChunk, chunk_text
from .generator import generate_answer
from .indexer import SearchIndex, build_index, tokenize
from .retriever import RetrievalResult, retrieve

# Advanced modules
from .embeddings import EmbeddingModel, cosine_similarity
from .hybrid_retriever import (
    AdvancedRetriever,
    HybridIndex,
    HybridRetrievalResult,
    RetrievalStrategy,
)
from .reranker import (
    CrossEncoderReranker,
    EnsembleReranker,
    MaximalMarginalRelevanceReranker,
    RerankedResult,
)
from .agent import (
    AgentDecision,
    QueryAnalyzer,
    RetrievalAgent,
    RetrievalMethod,
    RerankStrategy,
)
from .advanced_pipeline import (
    AdvancedRAGPipeline,
    AdvancedRagResponse,
    ProductMetadata,
    build_advanced_rag,
)

__all__ = [
    # Version
    "__version__",
    # Original modules
    "DocumentChunk",
    "chunk_text",
    "generate_answer",
    "SearchIndex",
    "build_index",
    "tokenize",
    "RetrievalResult",
    "retrieve",
    # Advanced modules
    "EmbeddingModel",
    "cosine_similarity",
    "AdvancedRetriever",
    "HybridIndex",
    "HybridRetrievalResult",
    "RetrievalStrategy",
    "CrossEncoderReranker",
    "EnsembleReranker",
    "MaximalMarginalRelevanceReranker",
    "RerankedResult",
    "AgentDecision",
    "QueryAnalyzer",
    "RetrievalAgent",
    "RetrievalMethod",
    "RerankStrategy",
    "AdvancedRAGPipeline",
    "AdvancedRagResponse",
    "ProductMetadata",
    "build_advanced_rag",
]
