from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunking import DocumentChunk

TOKEN_PATTERN = re.compile(r"\b[a-z0-9]+\b")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "because",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
}


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN_PATTERN.findall(text.lower()) if token not in STOPWORDS]


@dataclass(slots=True)
class IndexedChunk:
    chunk: DocumentChunk
    term_counts: Counter[str]
    tfidf_vector: dict[str, float]
    norm: float


@dataclass(slots=True)
class SearchIndex:
    chunks: list[IndexedChunk]
    idf: dict[str, float]


def build_index(chunks: list[DocumentChunk]) -> SearchIndex:
    document_frequencies: Counter[str] = Counter()
    tokenized_chunks: list[tuple[DocumentChunk, Counter[str]]] = []

    for chunk in chunks:
        term_counts = Counter(tokenize(chunk.text))
        if not term_counts:
            continue
        tokenized_chunks.append((chunk, term_counts))
        for term in term_counts:
            document_frequencies[term] += 1

    total_documents = len(tokenized_chunks)
    idf = {
        term: math.log((1 + total_documents) / (1 + doc_freq)) + 1
        for term, doc_freq in document_frequencies.items()
    }

    indexed_chunks: list[IndexedChunk] = []
    for chunk, term_counts in tokenized_chunks:
        max_count = max(term_counts.values())
        tfidf_vector = {
            term: (count / max_count) * idf[term]
            for term, count in term_counts.items()
        }
        norm = math.sqrt(sum(weight * weight for weight in tfidf_vector.values()))
        indexed_chunks.append(
            IndexedChunk(
                chunk=chunk,
                term_counts=term_counts,
                tfidf_vector=tfidf_vector,
                norm=norm,
            )
        )

    return SearchIndex(chunks=indexed_chunks, idf=idf)
