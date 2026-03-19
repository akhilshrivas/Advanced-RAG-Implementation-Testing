# Guided Walkthrough

## Step 1: Understand the Pipeline Shape

Every RAG system has this flow:

1. Load knowledge
2. Split it into chunks
3. Build a searchable representation
4. Retrieve relevant chunks for a query
5. Generate an answer from those chunks

In this project, those steps live in:

- `src/rag/chunking.py`
- `src/rag/indexer.py`
- `src/rag/retriever.py`
- `src/rag/generator.py`
- `src/rag/pipeline.py`

## Step 2: Inspect the Documents

The knowledge base is the markdown files in `data/docs/`.

Add a new `.md` file and the system will include it the next time you run the CLI.

## Step 3: See Why Chunking Exists

Large documents are hard to retrieve as a single block.

`chunk_text()` in `src/rag/chunking.py` creates overlapping windows of words so retrieval can find focused context without losing continuity.

## Step 4: See How Retrieval Works

`build_index()` in `src/rag/indexer.py` computes a small TF-IDF-style representation.

This means:

- Terms common in one chunk matter
- Terms common across all chunks matter less
- Query-chunk similarity can be measured numerically

`retrieve()` in `src/rag/retriever.py` compares the query vector with chunk vectors and returns the top matches.

## Step 5: See What Generation Means Here

This project does not call an external LLM.

Instead, `generate_answer()` in `src/rag/generator.py` selects the most question-aligned sentence from the retrieved chunks. That keeps the system local and makes the RAG structure easier to understand.

Later, you can replace this with:

- OpenAI or another LLM API
- A prompt containing the user question and retrieved chunks
- A rule telling the model not to answer outside the context

## Step 6: Learn the Main Lesson

RAG quality is usually bottlenecked by retrieval.

If retrieval improves, answers usually improve.
If retrieval is poor, even a strong generator often fails.

## Suggested Next Upgrade

After you are comfortable with this version, the next practical upgrade is:

1. Keep chunking as-is
2. Replace TF-IDF retrieval with embeddings
3. Replace extractive generation with an LLM prompt
