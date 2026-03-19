# Chunking

Chunking means splitting a large document into smaller sections that can be searched effectively.

If chunks are too large, retrieval becomes noisy because one chunk may contain many unrelated ideas. If chunks are too small, the system may miss important surrounding context. Good chunking balances precision and context.

Many RAG systems use overlapping chunks. Overlap helps preserve continuity across chunk boundaries. For example, if one concept starts near the end of a chunk, overlap allows the next chunk to contain part of it too.

Chunking strategy directly affects retrieval quality. It is one of the first knobs to tune in a RAG system.
