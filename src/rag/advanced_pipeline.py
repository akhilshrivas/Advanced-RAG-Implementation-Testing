"""Advanced RAG pipeline with AI Agent integration."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .agent import AgentDecision, RetrievalAgent, RetrievalMethod, RerankStrategy
from .chunking import DocumentChunk, chunk_text
from .embeddings import EmbeddingModel
from .hybrid_retriever import HybridIndex, HybridRetrievalResult, RetrievalStrategy
from .reranker import CrossEncoderReranker, EnsembleReranker, RerankedResult

if TYPE_CHECKING:
    from openai import OpenAI


@dataclass
class ProductMetadata:
    """Metadata extracted from product documents."""

    name: str = ""
    category: str = ""
    brand: str = ""
    price: float = 0.0
    price_raw: str = ""
    sub_category: list[str] = field(default_factory=list)


@dataclass
class AdvancedRagResponse:
    """Response from advanced RAG pipeline."""

    answer: str
    results: list[RerankedResult]
    agent_decision: AgentDecision
    metadata: dict[str, Any] = field(default_factory=dict)
    processing_info: dict[str, Any] = field(default_factory=dict)


def parse_product_metadata(chunk: DocumentChunk) -> ProductMetadata:
    """Parse product metadata from chunk text.

    Args:
        chunk: Document chunk with product info.

    Returns:
        Extracted product metadata.
    """
    text = chunk.text
    metadata = ProductMetadata()

    # Extract name from chunk_id or text
    if "::" in chunk.chunk_id:
        name_part = chunk.chunk_id.split("::")[0]
        metadata.name = name_part.replace("_", " ").title()

    # Extract category
    if "**Category:**" in text:
        for line in text.split("\n"):
            if "**Category:**" in line:
                metadata.category = line.split("**Category:**")[1].strip()
                break

    # Extract brand
    if "**Brand:**" in text:
        for line in text.split("\n"):
            if "**Brand:**" in line:
                metadata.brand = line.split("**Brand:**")[1].strip()
                break

    # Extract price
    if "**Price:**" in text:
        for line in text.split("\n"):
            if "**Price:**" in line:
                price_str = line.split("**Price:**")[1].strip()
                metadata.price_raw = price_str
                # Parse numeric value
                import re

                numbers = re.findall(r"[\d,]+", price_str)
                if numbers:
                    metadata.price = float(numbers[0].replace(",", ""))
                break

    # Extract sub-category
    if "**Sub-category:**" in text:
        for line in text.split("\n"):
            if "**Sub-category:**" in line:
                sub_cat_str = line.split("**Sub-category:**")[1].strip()
                metadata.sub_category = [s.strip() for s in sub_cat_str.split(",")]
                break

    return metadata


def load_product_documents(documents_dir: Path) -> tuple[list[DocumentChunk], dict[str, ProductMetadata]]:
    """Load and chunk product documents.

    Args:
        documents_dir: Directory containing product markdown files.

    Returns:
        Tuple of (chunks, metadata_dict).
    """
    chunks: list[DocumentChunk] = []
    metadata_dict: dict[str, ProductMetadata] = {}

    # Use larger chunk size for products to keep specs together
    chunk_size = 150
    overlap = 30

    for path in sorted(documents_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        file_chunks = chunk_text(source=path.stem, text=text, chunk_size=chunk_size, overlap=overlap)

        for chunk in file_chunks:
            chunks.append(chunk)
            # Parse metadata from first chunk of each document
            if chunk.chunk_id.endswith("::chunk-1"):
                metadata_dict[chunk.chunk_id] = parse_product_metadata(chunk)

    return chunks, metadata_dict


class AdvancedRAGPipeline:
    """Advanced RAG pipeline with AI Agent, hybrid search, and re-ranking."""

    def __init__(
        self,
        documents_dir: Path,
        openai_client: OpenAI | None = None,
        use_llm_agent: bool = False,
        use_reranking: bool = True,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        """Initialize the advanced RAG pipeline.

        Args:
            documents_dir: Directory containing documents.
            openai_client: Optional OpenAI client for LLM agent.
            use_llm_agent: Whether to use LLM for agent decisions.
            use_reranking: Whether to use re-ranking.
            embedding_model_name: Name of embedding model.
            reranker_model_name: Name of cross-encoder reranker model.
        """
        self.documents_dir = documents_dir
        self.use_reranking = use_reranking

        # Initialize components
        self.embedding_model = EmbeddingModel(embedding_model_name)

        # Initialize agent
        self.agent = RetrievalAgent(
            client=openai_client,
            use_llm=use_llm_agent and openai_client is not None,
        )

        # Load and index documents
        self.chunks, self.metadata = load_product_documents(documents_dir)
        self.index = HybridIndex(self.chunks, self.embedding_model)

        # Initialize reranker
        if use_reranking:
            self.reranker = EnsembleReranker(cross_encoder_top_k=10, mmr_top_k=5)
        else:
            self.reranker = CrossEncoderReranker(top_k=5)

    def query(
        self,
        question: str,
        apply_filters: bool = True,
    ) -> AdvancedRagResponse:
        """Query the RAG system.

        Args:
            question: User question.
            apply_filters: Whether to apply extracted filters.

        Returns:
            Advanced RAG response.
        """
        # Step 1: Agent decides retrieval strategy
        agent_decision = self.agent.decide(question)

        # Step 2: Apply filters if enabled
        filtered_chunks = self.chunks
        if apply_filters and agent_decision.extracted_filters:
            filtered_chunks = self._apply_filters(
                self.chunks,
                agent_decision.extracted_filters,
            )
            if filtered_chunks:
                # Rebuild index with filtered chunks
                temp_index = HybridIndex(filtered_chunks, self.embedding_model)
            else:
                temp_index = self.index
        else:
            temp_index = self.index

        # Step 3: Retrieve using agent's strategy
        retrieval_strategy = RetrievalStrategy(
            method=agent_decision.retrieval_method.value,
            alpha=agent_decision.alpha,
            top_k=agent_decision.top_k + 3,  # Get extra for reranking
            k_factor=agent_decision.top_k * 2,
        )

        from .hybrid_retriever import AdvancedRetriever

        retriever = AdvancedRetriever(temp_index, retrieval_strategy)
        results = retriever.retrieve(question)

        # Step 4: Re-rank results
        if self.use_reranking and results:
            reranked_results = self.reranker.rerank(question, results)
        else:
            # Convert to RerankedResult format
            reranked_results = []
            for i, r in enumerate(results[: agent_decision.top_k]):
                reranked_results.append(
                    RerankedResult(
                        chunk_id=r.chunk_id,
                        source=r.source,
                        text=r.text,
                        original_score=r.combined_score,
                        rerank_score=r.combined_score,
                        rank=i + 1,
                    )
                )

        # Step 5: Generate answer
        answer = self._generate_answer(question, reranked_results, agent_decision)

        # Build processing info
        processing_info = {
            "retrieval_method": agent_decision.retrieval_method.value,
            "rerank_strategy": agent_decision.rerank_strategy.value,
            "top_k": agent_decision.top_k,
            "alpha": agent_decision.alpha,
            "filters_applied": bool(apply_filters and agent_decision.extracted_filters),
            "chunks_searched": len(filtered_chunks),
        }

        return AdvancedRagResponse(
            answer=answer,
            results=reranked_results,
            agent_decision=agent_decision,
            metadata=self.metadata,
            processing_info=processing_info,
        )

    def _apply_filters(
        self,
        chunks: list[DocumentChunk],
        filters: dict[str, Any],
    ) -> list[DocumentChunk]:
        """Apply extracted filters to chunks.

        Args:
            chunks: List of chunks to filter.
            filters: Dictionary of filters.

        Returns:
            Filtered list of chunks.
        """
        if not filters:
            return chunks

        filtered = chunks

        # Price filter
        if "price" in filters:
            price_filter = filters["price"]
            max_price = price_filter.get("max")
            min_price = price_filter.get("min", 0)

            if max_price:
                filtered = [
                    c
                    for c in filtered
                    if self._get_chunk_price(c) <= max_price
                ]
            if min_price:
                filtered = [
                    c
                    for c in filtered
                    if self._get_chunk_price(c) >= min_price
                ]

        # Category filter
        if "category" in filters:
            categories = [c.lower() for c in filters["category"]]
            filtered = [
                c
                for c in filtered
                if any(cat in c.text.lower() for cat in categories)
            ]

        # Brand filter
        if "brand" in filters:
            brands = [b.lower() for b in filters["brand"]]
            filtered = [
                c
                for c in filtered
                if any(brand in c.text.lower() for brand in brands)
            ]

        return filtered if filtered else chunks

    def _get_chunk_price(self, chunk: DocumentChunk) -> float:
        """Get price from chunk metadata."""
        # Find metadata for this chunk's document
        base_id = chunk.chunk_id.split("::")[0]
        for meta_id, meta in self.metadata.items():
            if meta_id.startswith(base_id):
                return meta.price
        return 0.0

    def _generate_answer(
        self,
        question: str,
        results: list[RerankedResult],
        agent_decision: AgentDecision,
    ) -> str:
        """Generate answer from retrieved results.

        Args:
            question: User question.
            results: Re-ranked results.
            agent_decision: Agent's decision info.

        Returns:
            Generated answer.
        """
        if not results:
            return (
                "I couldn't find relevant products matching your query. "
                "Try adjusting your search terms or budget constraints."
            )

        # Build context from results
        context_parts = []
        products_mentioned = set()

        for result in results[:3]:  # Use top 3 results
            # Extract product name from source
            product_name = result.source.replace("_", " ").title()
            if product_name not in products_mentioned:
                products_mentioned.add(product_name)
                context_parts.append(f"- **{product_name}**: {result.text[:200]}...")

        context = "\n".join(context_parts)

        # Build answer based on intent
        intent = agent_decision.query_intent

        if intent == "comparison":
            answer = self._generate_comparison_answer(question, results)
        elif intent == "recommendation":
            answer = self._generate_recommendation_answer(question, results)
        else:
            answer = self._generate_standard_answer(question, results, context)

        return answer

    def _generate_standard_answer(
        self,
        question: str,
        results: list[RerankedResult],
        context: str,
    ) -> str:
        """Generate standard answer."""
        top_result = results[0]
        product_name = top_result.source.replace("_", " ").title()

        answer = (
            f"Based on your query, I found relevant products:\n\n"
            f"{context}\n\n"
            f"**Top Match: {product_name}**\n\n"
            f"The search retrieved information about {product_name} which appears to match your requirements. "
            f"Review the specifications and features above to see if it meets your needs."
        )

        return answer

    def _generate_recommendation_answer(
        self,
        question: str,
        results: list[RerankedResult],
    ) -> str:
        """Generate recommendation-style answer."""
        if len(results) == 1:
            product_name = results[0].source.replace("_", " ").title()
            return (
                f"**I recommend: {product_name}**\n\n"
                f"This product best matches your requirements based on the specifications and features. "
                f"Check the details in the retrieved information above."
            )

        # Multiple recommendations
        answer = "**My Recommendations:**\n\n"

        for i, result in enumerate(results[:3], 1):
            product_name = result.source.replace("_", " ").title()
            answer += f"{i}. **{product_name}** - Rank #{i} based on relevance to your query.\n"

        answer += (
            f"\n**Top Pick:** {results[0].source.replace('_', ' ').title()}\n\n"
            f"This product offers the best match for your requirements. "
            f"Consider your specific needs and budget when making the final decision."
        )

        return answer

    def _generate_comparison_answer(
        self,
        question: str,
        results: list[RerankedResult],
    ) -> str:
        """Generate comparison-style answer."""
        if len(results) < 2:
            return self._generate_recommendation_answer(question, results)

        answer = "**Comparison:**\n\n"

        products = []
        for result in results[:3]:
            product_name = result.source.replace("_", " ").title()
            products.append(product_name)

        for i, product in enumerate(products, 1):
            answer += f"{i}. **{product}**\n"

        answer += (
            f"\n**Summary:** These products offer different value propositions. "
            f"Compare their specifications, prices, and features to choose the best fit for your needs.\n\n"
            f"**Best Overall:** {products[0]}\n"
            f"**Consider Also:** {products[1] if len(products) > 1 else 'N/A'}"
        )

        return answer


def build_advanced_rag(
    documents_dir: Path,
    use_llm_agent: bool = False,
    use_reranking: bool = True,
    openai_api_key: str | None = None,
) -> AdvancedRAGPipeline:
    """Build an advanced RAG pipeline.

    Args:
        documents_dir: Directory containing documents.
        use_llm_agent: Whether to use LLM for agent.
        use_reranking: Whether to use reranking.
        openai_api_key: Optional OpenAI API key.

    Returns:
        Configured AdvancedRAGPipeline.
    """
    # Initialize OpenAI client if key provided
    openai_client = None
    if openai_api_key:
        from openai import OpenAI

        openai_client = OpenAI(api_key=openai_api_key)
    elif os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI

        openai_client = OpenAI()

    return AdvancedRAGPipeline(
        documents_dir=documents_dir,
        openai_client=openai_client,
        use_llm_agent=use_llm_agent,
        use_reranking=use_reranking,
    )
