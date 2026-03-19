from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .rag.advanced_pipeline import build_advanced_rag
from .rag.pipeline import answer_question, build_rag_index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Advanced RAG + AI Agent CLI for product recommendations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic query
  python -m src.main "Best laptops under 60000 for coding"

  # With verbose output
  python -m src.main "Compare gaming laptops" --verbose

  # Use LLM-based agent (requires OPENAI_API_KEY)
  python -m src.main "Best phone for photography" --use-llm-agent

  # Output as JSON
  python -m src.main "laptops under 80000" --json

  # Use original simple RAG
  python -m src.main "What is chunking?" --simple
        """,
    )

    # Query argument
    parser.add_argument("question", help="Question to ask the RAG system.")

    # Document directory
    parser.add_argument(
        "--docs-dir",
        default=Path("data/products"),
        type=Path,
        help="Directory containing markdown documents (default: data/products)",
    )

    # Mode selection
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Use original simple RAG instead of advanced pipeline",
    )

    # Advanced options
    parser.add_argument(
        "--use-llm-agent",
        action="store_true",
        help="Use LLM-based agent for retrieval decisions (requires OPENAI_API_KEY)",
    )

    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Disable re-ranking of results",
    )

    parser.add_argument(
        "--no-filters",
        action="store_true",
        help="Disable automatic filter extraction and application",
    )

    # Output options
    parser.add_argument(
        "--top-k",
        default=5,
        type=int,
        help="Number of results to return (default: 5)",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed output including agent decisions and scores",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Output response as JSON",
    )

    return parser


def run_simple_rag(args: argparse.Namespace) -> dict:
    """Run the original simple RAG pipeline."""
    index = build_rag_index(args.docs_dir)
    response = answer_question(index=index, question=args.question, top_k=args.top_k)

    return {
        "answer": response.answer,
        "results": [
            {
                "chunk_id": r.chunk_id,
                "source": r.source,
                "score": r.score,
                "text": r.text,
            }
            for r in response.results
        ],
    }


def run_advanced_rag(args: argparse.Namespace) -> dict:
    """Run the advanced RAG pipeline with AI Agent."""
    # Get OpenAI API key from environment
    openai_api_key = os.getenv("OPENAI_API_KEY")

    # Build pipeline
    pipeline = build_advanced_rag(
        documents_dir=args.docs_dir,
        use_llm_agent=args.use_llm_agent and openai_api_key is not None,
        use_reranking=not args.no_rerank,
        openai_api_key=openai_api_key,
    )

    # Query
    response = pipeline.query(
        question=args.question,
        apply_filters=not args.no_filters,
    )

    # Format response
    result = {
        "answer": response.answer,
        "agent_decision": {
            "retrieval_method": response.agent_decision.retrieval_method.value,
            "rerank_strategy": response.agent_decision.rerank_strategy.value,
            "top_k": response.agent_decision.top_k,
            "alpha": response.agent_decision.alpha,
            "reasoning": response.agent_decision.reasoning,
            "query_intent": response.agent_decision.query_intent,
            "extracted_filters": response.agent_decision.extracted_filters,
        },
        "results": [
            {
                "rank": r.rank,
                "chunk_id": r.chunk_id,
                "source": r.source,
                "original_score": r.original_score,
                "rerank_score": r.rerank_score,
                "text": r.text[:300] + "..." if len(r.text) > 300 else r.text,
            }
            for r in response.results
        ],
        "processing_info": response.processing_info,
    }

    return result


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.simple:
        result = run_simple_rag(args)
    else:
        result = run_advanced_rag(args)

    # Output
    if args.json:
        print(json.dumps(result, indent=2))
    elif args.verbose:
        print("=" * 60)
        print("🤖 AGENT DECISION")
        print("=" * 60)
        if "agent_decision" in result:
            ad = result["agent_decision"]
            print(f"Intent: {ad['query_intent']}")
            print(f"Retrieval: {ad['retrieval_method']} (alpha={ad['alpha']})")
            print(f"Re-ranking: {ad['rerank_strategy']}")
            print(f"Top-K: {ad['top_k']}")
            print(f"Reasoning: {ad['reasoning']}")
            if ad["extracted_filters"]:
                print(f"Filters: {ad['extracted_filters']}")
        print()

        print("=" * 60)
        print("📦 ANSWER")
        print("=" * 60)
        print(result["answer"])
        print()

        print("=" * 60)
        print("📊 RESULTS")
        print("=" * 60)
        for r in result["results"]:
            print(f"\n#{r['rank']} | {r['source']} | score={r['rerank_score']:.3f}")
            print(f"   {r['text'][:150]}...")

        if "processing_info" in result:
            print()
            print("=" * 60)
            print("⚙️  PROCESSING INFO")
            print("=" * 60)
            for key, value in result["processing_info"].items():
                print(f"   {key}: {value}")
    else:
        # Simple output
        print("=== Answer ===")
        print(result["answer"])
        print()
        print("=== Top Results ===")
        for r in result["results"][:3]:
            print(f"- {r['source']} (score: {r['rerank_score']:.3f})")


if __name__ == "__main__":
    main()
