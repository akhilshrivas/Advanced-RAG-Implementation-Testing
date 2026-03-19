"""AI Agent module for intelligent retrieval strategy selection."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openai import OpenAI


class RetrievalMethod(str, Enum):
    """Retrieval method options."""

    KEYWORD = "keyword"
    VECTOR = "vector"
    HYBRID = "hybrid"


class RerankStrategy(str, Enum):
    """Re-ranking strategy options."""

    NONE = "none"
    CROSS_ENCODER = "cross_encoder"
    MMR = "mmr"
    ENSEMBLE = "ensemble"


@dataclass
class AgentDecision:
    """Decision made by the AI agent."""

    retrieval_method: RetrievalMethod = RetrievalMethod.HYBRID
    rerank_strategy: RerankStrategy = RerankStrategy.CROSS_ENCODER
    top_k: int = 5
    alpha: float = 0.5  # Weight for vector search in hybrid mode
    reasoning: str = ""
    extracted_filters: dict[str, Any] = field(default_factory=dict)
    query_intent: str = ""


class QueryAnalyzer:
    """Analyzes queries to extract intent and filters."""

    # Patterns for extracting filters
    PRICE_PATTERNS = [
        re.compile(r"under\s*[\$]?(\d+(?:,\d{3})*(?:\.\d{2})?)", re.IGNORECASE),
        re.compile(r"below\s*[\$]?(\d+(?:,\d{3})*(?:\.\d{2})?)", re.IGNORECASE),
        re.compile(r"[\$]?(\d+(?:,\d{3})*(?:\.\d{2})?)\s*to\s*[\$]?(\d+(?:,\d{3})*(?:\.\d{2})?)", re.IGNORECASE),
        re.compile(r"budget\s*[\$]?(\d+(?:,\d{3})*(?:\.\d{2})?)", re.IGNORECASE),
    ]

    CATEGORY_PATTERNS = [
        re.compile(r"\b(laptops?|phones?|tablets?|headphones?|cameras?|monitors?|keyboards?|mice?)\b", re.IGNORECASE),
        re.compile(r"\b(gaming|coding|office|student|professional|business)\b", re.IGNORECASE),
    ]

    BRAND_PATTERNS = [
        re.compile(r"\b(apple|samsung|dell|hp|lenovo|asus|acer|sony|lg|razer)\b", re.IGNORECASE),
    ]

    INTENT_KEYWORDS = {
        "comparison": ["compare", "vs", "versus", "better", "which"],
        "recommendation": ["best", "recommend", "suggest", "top"],
        "information": ["what", "how", "why", "explain", "describe"],
        "filtering": ["under", "below", "cheap", "affordable", "budget"],
    }

    def analyze(self, query: str) -> tuple[str, dict[str, Any]]:
        """Analyze query to extract intent and filters.

        Args:
            query: User query.

        Returns:
            Tuple of (intent, filters_dict).
        """
        query_lower = query.lower()

        # Detect intent
        intent = self._detect_intent(query_lower)

        # Extract filters
        filters: dict[str, Any] = {}

        # Price filters
        price_filter = self._extract_price(query)
        if price_filter:
            filters["price"] = price_filter

        # Category filters
        category_filter = self._extract_category(query)
        if category_filter:
            filters["category"] = category_filter

        # Brand filters
        brand_filter = self._extract_brand(query)
        if brand_filter:
            filters["brand"] = brand_filter

        return intent, filters

    def _detect_intent(self, query_lower: str) -> str:
        """Detect the intent of the query."""
        scores: dict[str, int] = {
            "comparison": 0,
            "recommendation": 0,
            "information": 0,
            "filtering": 0,
        }

        for intent, keywords in self.INTENT_KEYWORDS.items():
            for keyword in keywords:
                if keyword in query_lower:
                    scores[intent] += 1

        # Return highest scoring intent
        return max(scores, key=scores.get) if any(scores.values()) else "recommendation"

    def _extract_price(self, query: str) -> dict[str, float] | None:
        """Extract price constraints from query."""
        for pattern in self.PRICE_PATTERNS:
            match = pattern.search(query)
            if match:
                groups = match.groups()
                if len(groups) == 2:
                    # Range
                    return {
                        "min": float(groups[0].replace(",", "")),
                        "max": float(groups[1].replace(",", "")),
                    }
                else:
                    # Maximum price
                    return {"max": float(groups[0].replace(",", ""))}
        return None

    def _extract_category(self, query: str) -> list[str] | None:
        """Extract category from query."""
        categories = []
        for pattern in self.CATEGORY_PATTERNS:
            matches = pattern.findall(query)
            categories.extend(matches)
        return categories if categories else None

    def _extract_brand(self, query: str) -> list[str] | None:
        """Extract brand from query."""
        brands = []
        for pattern in self.BRAND_PATTERNS:
            matches = pattern.findall(query)
            brands.extend(matches)
        return brands if brands else None


class RetrievalAgent:
    """AI Agent that decides retrieval strategy based on query analysis."""

    def __init__(
        self,
        client: OpenAI | None = None,
        model: str = "gpt-3.5-turbo",
        use_llm: bool = False,
    ) -> None:
        """Initialize the retrieval agent.

        Args:
            client: OpenAI client (optional, for LLM-based decisions).
            model: Model to use for LLM-based decisions.
            use_llm: Whether to use LLM for decision making.
        """
        self._client = client
        self._model = model
        self.use_llm = use_llm
        self.analyzer = QueryAnalyzer()

    def decide(self, query: str) -> AgentDecision:
        """Decide retrieval strategy for the given query.

        Args:
            query: User query.

        Returns:
            Agent decision with retrieval parameters.
        """
        if self.use_llm and self._client:
            return self._llm_decide(query)
        return self._rule_based_decide(query)

    def _rule_based_decide(self, query: str) -> AgentDecision:
        """Make retrieval decision using rule-based approach."""
        intent, filters = self.analyzer.analyze(query)

        # Decide retrieval method based on query characteristics
        query_lower = query.lower()

        # Long, descriptive queries benefit from vector search
        if len(query.split()) > 10:
            retrieval_method = RetrievalMethod.VECTOR
            alpha = 0.7
        # Queries with specific terms benefit from keyword search
        elif len(filters.get("category", []) or []) > 0 or len(filters.get("brand", []) or []) > 0:
            retrieval_method = RetrievalMethod.HYBRID
            alpha = 0.5
        # Short queries use hybrid
        else:
            retrieval_method = RetrievalMethod.HYBRID
            alpha = 0.5

        # Decide re-ranking strategy
        if intent in ("comparison", "recommendation"):
            rerank_strategy = RerankStrategy.ENSEMBLE
            top_k = 7
        elif intent == "filtering":
            rerank_strategy = RerankStrategy.CROSS_ENCODER
            top_k = 5
        else:
            rerank_strategy = RerankStrategy.CROSS_ENCODER
            top_k = 5

        reasoning = (
            f"Intent detected: {intent}. "
            f"Retrieval: {retrieval_method.value} (alpha={alpha}). "
            f"Re-ranking: {rerank_strategy.value}. "
            f"Filters extracted: {filters}"
        )

        return AgentDecision(
            retrieval_method=retrieval_method,
            rerank_strategy=rerank_strategy,
            top_k=top_k,
            alpha=alpha,
            reasoning=reasoning,
            extracted_filters=filters,
            query_intent=intent,
        )

    def _llm_decide(self, query: str) -> AgentDecision:
        """Make retrieval decision using LLM."""
        if not self._client:
            return self._rule_based_decide(query)

        prompt = f"""Analyze this search query and decide the best retrieval strategy.

Query: "{query}"

Respond with a JSON object containing:
- retrieval_method: "keyword", "vector", or "hybrid"
- rerank_strategy: "none", "cross_encoder", "mmr", or "ensemble"
- top_k: number of results to retrieve (3-10)
- alpha: weight for vector search if hybrid (0.0-1.0)
- reasoning: brief explanation
- extracted_filters: object with price, category, brand if found
- query_intent: "comparison", "recommendation", "information", or "filtering"

Example response:
{{
    "retrieval_method": "hybrid",
    "rerank_strategy": "ensemble",
    "top_k": 7,
    "alpha": 0.6,
    "reasoning": "Query contains both specific product terms and use-case descriptions",
    "extracted_filters": {{"price": {{"max": 60000}}, "category": ["laptops", "gaming"]}},
    "query_intent": "recommendation"
}}
"""

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": "You are a retrieval strategy assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=500,
            )

            content = response.choices[0].message.content or ""
            # Extract JSON from response
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                decision_dict = json.loads(json_match.group())
                return AgentDecision(
                    retrieval_method=RetrievalMethod(decision_dict.get("retrieval_method", "hybrid")),
                    rerank_strategy=RerankStrategy(decision_dict.get("rerank_strategy", "cross_encoder")),
                    top_k=decision_dict.get("top_k", 5),
                    alpha=decision_dict.get("alpha", 0.5),
                    reasoning=decision_dict.get("reasoning", ""),
                    extracted_filters=decision_dict.get("extracted_filters", {}),
                    query_intent=decision_dict.get("query_intent", ""),
                )
        except Exception:
            # Fallback to rule-based
            pass

        return self._rule_based_decide(query)
