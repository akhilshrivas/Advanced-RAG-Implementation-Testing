from __future__ import annotations

import re

from .indexer import tokenize
from .retriever import RetrievalResult

SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


def _select_best_sentence(question: str, results: list[RetrievalResult]) -> str:
    question_terms = set(tokenize(question))
    best_sentence = results[0].text
    best_score = -1.0

    for result in results:
        sentences = SENTENCE_SPLIT_PATTERN.split(result.text)
        for sentence in sentences:
            sentence_terms = set(tokenize(sentence))
            overlap = len(question_terms & sentence_terms)
            score = overlap * 10 + result.score
            if score > best_score:
                best_score = score
                best_sentence = sentence.strip()

    return best_sentence


def generate_answer(question: str, results: list[RetrievalResult]) -> str:
    if not results:
        return (
            "I could not find supporting context in the knowledge base. "
            "In a full RAG system, this is where you should return uncertainty instead of guessing."
        )

    best_match = results[0]
    best_sentence = _select_best_sentence(question, results)
    supporting_sources = ", ".join(sorted({result.source for result in results}))

    return (
        f"Question: {question}\n\n"
        f"Answer: Based on the retrieved context, {best_sentence}\n\n"
        f"Why this answer: The system selected the most relevant chunk from {best_match.source} "
        f"and also considered supporting context from {supporting_sources}."
    )
