"""Demo script to test the Advanced RAG + AI Agent system."""
from __future__ import annotations

from pathlib import Path

from src.rag.advanced_pipeline import build_advanced_rag


def main() -> None:
    """Run demo queries."""
    print("=" * 70)
    print("🚀 Advanced RAG + AI Agent Demo")
    print("=" * 70)

    # Build pipeline
    print("\n📦 Loading documents and building index...")
    pipeline = build_advanced_rag(
        documents_dir=Path("data/products"),
        use_llm_agent=False,  # Set to True if you have OPENAI_API_KEY
        use_reranking=True,
    )
    print(f"✅ Indexed {len(pipeline.chunks)} chunks from {len(pipeline.metadata)} products")

    # Demo queries
    queries = [
        "Best laptops under 60000 for coding",
        "Compare Samsung and OnePlus phones",
        "Best phone for photography under 50000",
        "Gaming laptops with good battery life",
    ]

    for i, query in enumerate(queries, 1):
        print(f"\n{'=' * 70}")
        print(f"🔍 Query {i}: {query}")
        print("=" * 70)

        response = pipeline.query(question=query)

        print(f"\n🤖 Agent Decision:")
        print(f"   Intent: {response.agent_decision.query_intent}")
        print(f"   Retrieval: {response.agent_decision.retrieval_method.value}")
        print(f"   Re-ranking: {response.agent_decision.rerank_strategy.value}")
        if response.agent_decision.extracted_filters:
            print(f"   Filters: {response.agent_decision.extracted_filters}")

        print(f"\n📦 Answer:")
        print(f"   {response.answer[:200]}...")

        print(f"\n📊 Top Results:")
        for result in response.results[:3]:
            print(f"   #{result.rank} {result.source} (score: {result.rerank_score:.3f})")

    print(f"\n{'=' * 70}")
    print("✅ Demo complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
