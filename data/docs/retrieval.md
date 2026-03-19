# Retrieval

Retrieval is the process of finding the most relevant chunks for a user query.

There are different ways to retrieve:

- Keyword or lexical retrieval, such as TF-IDF or BM25
- Semantic retrieval using embeddings
- Hybrid retrieval that combines both

Lexical retrieval is easy to understand and often works well when query words closely match document words. Semantic retrieval is stronger when the wording differs but the meaning is similar.

In a RAG system, retrieval quality is critical. If the retriever returns irrelevant chunks, the generator receives bad context and may answer poorly.
