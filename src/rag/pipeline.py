from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunking import DocumentChunk, chunk_text
from .generator import generate_answer
from .indexer import SearchIndex, build_index
from .retriever import RetrievalResult, retrieve


@dataclass(slots=True)
class RagResponse:
    answer: str
    results: list[RetrievalResult]


def load_documents(documents_dir: Path) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for path in sorted(documents_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_text(source=path.name, text=text))
    return chunks


def build_rag_index(documents_dir: Path) -> SearchIndex:
    chunks = load_documents(documents_dir)
    return build_index(chunks)


def answer_question(index: SearchIndex, question: str, top_k: int = 3) -> RagResponse:
    results = retrieve(index, question, top_k=top_k)
    answer = generate_answer(question, results)
    return RagResponse(answer=answer, results=results)
