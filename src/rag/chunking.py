from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: str
    source: str
    text: str


def chunk_text(source: str, text: str, chunk_size: int = 80, overlap: int = 20) -> list[DocumentChunk]:
    words = text.split()
    if not words:
        return []

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[DocumentChunk] = []
    start = 0
    chunk_number = 1

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_text_value = " ".join(chunk_words)
        chunks.append(
            DocumentChunk(
                chunk_id=f"{source}::chunk-{chunk_number}",
                source=source,
                text=chunk_text_value,
            )
        )
        if end == len(words):
            break
        start += chunk_size - overlap
        chunk_number += 1

    return chunks
