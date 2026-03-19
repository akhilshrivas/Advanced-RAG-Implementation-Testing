from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .indexer import SearchIndex, tokenize


@dataclass(slots=True)
class RetrievalResult:
    chunk_id: str
    source: str
    score: float
    text: str


def retrieve(index: SearchIndex, query: str, top_k: int = 3) -> list[RetrievalResult]:
    query_terms = tokenize(query)
    if not query_terms:
        return []

    query_counts = Counter(query_terms)
    max_count = max(query_counts.values())
    query_vector = {
        term: (count / max_count) * index.idf.get(term, 0.0)
        for term, count in query_counts.items()
        if term in index.idf
    }
    query_norm = math.sqrt(sum(weight * weight for weight in query_vector.values()))
    if query_norm == 0:
        return []

    results: list[RetrievalResult] = []
    for indexed_chunk in index.chunks:
        if indexed_chunk.norm == 0:
            continue
        dot_product = sum(
            query_vector.get(term, 0.0) * indexed_chunk.tfidf_vector.get(term, 0.0)
            for term in query_vector
        )
        score = dot_product / (query_norm * indexed_chunk.norm)
        if score > 0:
            results.append(
                RetrievalResult(
                    chunk_id=indexed_chunk.chunk.chunk_id,
                    source=indexed_chunk.chunk.source,
                    score=score,
                    text=indexed_chunk.chunk.text,
                )
            )

    results.sort(key=lambda item: item.score, reverse=True)
    return results[:top_k]
