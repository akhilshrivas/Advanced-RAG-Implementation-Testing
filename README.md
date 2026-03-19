# Advanced RAG + AI Agent Integration

A production-ready RAG (Retrieval-Augmented Generation) system with AI Agent integration, hybrid search, and re-ranking capabilities.

## 🎯 What This Builds

This is an **AI Product Advisor** that demonstrates advanced RAG techniques used in production systems:

- **Multi-document RAG**: Search across multiple product documents
- **Hybrid Search**: Combine keyword (BM25) + vector (FAISS) retrieval
- **Query Optimization**: AI Agent decides optimal retrieval strategy
- **Re-ranking**: Cross-encoder + MMR for better result ordering
- **Filter Extraction**: Automatically extract price, category, brand filters

## 🏗️ Architecture

```
User Query
    ↓
AI Agent (decides strategy)
    ↓
┌───────────────────────────────┐
│  Hybrid Retrieval             │
│  ├─ Keyword (BM25)            │
│  └─ Vector (FAISS + Embeddings)│
└───────────────────────────────┘
    ↓
Re-Ranking (Cross-Encoder + MMR)
    ↓
LLM (Generate + Explain)
    ↓
Final Answer
```

## 📦 Installation

```bash
# Install dependencies
pip install -e .

# Or with dev dependencies
pip install -e ".[dev]"
```

## 🚀 Quick Start

### Basic Usage

```bash
# Ask a product question
python -m src.main "Best laptops under 60000 for coding and gaming"
```

### Verbose Mode (Recommended)

```bash
# See agent decisions and detailed results
python -m src.main "Best laptops under 60000 for coding" --verbose
```

### JSON Output

```bash
# Get structured output
python -m src.main "gaming laptops under 100000" --json
```

### With LLM Agent

```bash
# Use LLM for smarter retrieval decisions (requires OPENAI_API_KEY)
export OPENAI_API_KEY="your-key-here"
python -m src.main "Best phone for photography under 50000" --use-llm-agent --verbose
```

## 📖 CLI Options

| Option | Description |
|--------|-------------|
| `question` | Your query (required) |
| `--docs-dir` | Documents directory (default: `data/products`) |
| `--simple` | Use original simple RAG |
| `--use-llm-agent` | Use LLM for agent decisions |
| `--no-rerank` | Disable re-ranking |
| `--no-filters` | Disable filter extraction |
| `--top-k` | Number of results (default: 5) |
| `--verbose` | Show detailed output |
| `--json` | Output as JSON |

## 🧪 Example Queries

Try these queries to see different capabilities:

```bash
# Budget filtering
python -m src.main "laptops under 50000" --verbose

# Use-case based
python -m src.main "best laptop for coding and gaming" --verbose

# Comparison
python -m src.main "compare Samsung and OnePlus phones" --verbose

# Category + budget
python -m src.main "gaming laptops under 80000" --verbose

# Photography focus
python -m src.main "best phone for photography under 60000" --verbose
```

## 📁 Project Structure

```
RAG/
├── data/
│   ├── docs/              # Original RAG docs (chunking, retrieval, etc.)
│   └── products/          # Product dataset (laptops, phones)
├── src/
│   ├── main.py            # CLI entry point
│   └── rag/
│       ├── __init__.py    # Package exports
│       ├── agent.py       # AI Agent for retrieval decisions
│       ├── advanced_pipeline.py  # Complete RAG pipeline
│       ├── chunking.py    # Document chunking
│       ├── embeddings.py  # Embedding model wrapper
│       ├── generator.py   # Answer generation
│       ├── hybrid_retriever.py   # Hybrid (BM25 + FAISS) retrieval
│       ├── indexer.py     # TF-IDF indexing
│       ├── pipeline.py    # Original simple pipeline
│       ├── reranker.py    # Cross-encoder + MMR re-ranking
│       └── retriever.py   # Original TF-IDF retriever
├── notebooks/
│   └── rag_workshop.ipynb # Interactive tutorial
└── pyproject.toml
```

## 🔬 Key Components

### 1. AI Agent (`agent.py`)

Decides retrieval strategy based on query analysis:

- **Intent Detection**: comparison, recommendation, information, filtering
- **Filter Extraction**: price, category, brand
- **Strategy Selection**: keyword vs vector vs hybrid
- **Re-ranking Decision**: none, cross_encoder, mmr, ensemble

### 2. Hybrid Retriever (`hybrid_retriever.py`)

Combines two retrieval methods:

- **BM25**: Keyword-based lexical search
- **FAISS**: Vector-based semantic search
- **Weighted Combination**: Configurable alpha parameter

### 3. Re-ranker (`reranker.py`)

Improves result quality:

- **Cross-Encoder**: Fine-tuned relevance scoring
- **MMR (Maximal Marginal Relevance)**: Diversity-aware ranking
- **Ensemble**: Combines both for best results

### 4. Advanced Pipeline (`advanced_pipeline.py`)

Orchestrates the complete flow:

1. Agent analyzes query
2. Extracts filters (price, category, brand)
3. Selects retrieval strategy
4. Retrieves candidates
5. Re-ranks results
6. Generates contextual answer

## 🎓 Learning Outcomes

After building this, you'll understand:

1. **Hybrid Search**: Why combine keyword + vector retrieval
2. **Re-ranking**: How cross-encoders improve result quality
3. **Query Analysis**: Extracting intent and filters from queries
4. **Agent-based Retrieval**: Letting LLM decide retrieval strategy
5. **Production Patterns**: What real RAG systems look like

## 🔧 Customization

### Change Embedding Model

```python
from src.rag.embeddings import EmbeddingModel

# Use a different model
model = EmbeddingModel("all-mpnet-base-v2")  # Better quality, slower
```

### Adjust Hybrid Weights

```python
from src.rag.hybrid_retriever import RetrievalStrategy

# More weight on vector search
strategy = RetrievalStrategy(method="hybrid", alpha=0.8)
```

### Disable Components

```bash
# Without re-ranking (faster, lower quality)
python -m src.main "query" --no-rerank

# Without filters
python -m src.main "query" --no-filters
```

## 📊 Sample Output

```bash
$ python -m src.main "Best laptops under 60000 for coding" --verbose

============================================================
🤖 AGENT DECISION
============================================================
Intent: recommendation
Retrieval: hybrid (alpha=0.5)
Re-ranking: ensemble
Top-K: 7
Reasoning: Intent detected: recommendation. Retrieval: hybrid...
Filters: {'price': {'max': 60000.0}, 'category': ['laptops', 'coding']}

============================================================
📦 ANSWER
============================================================
**My Recommendations:**

1. **ASUS TUF Gaming A15** - Rank #1 based on relevance...
2. **Acer Aspire 5** - Rank #2 based on relevance...

**Top Pick:** ASUS TUF Gaming A15

============================================================
📊 RESULTS
============================================================
#1 | asus_tuf_a15 | score=0.892
   Product: ASUS TUF Gaming A15 Category: Laptops Brand: ASUS...

#2 | acer_aspire_5 | score=0.756
   Product: Acer Aspire 5 Category: Laptops Brand: Acer...
```

## 🚀 Next Steps

1. **Add Your Dataset**: Replace `data/products/` with your documents
2. **Connect LLM**: Set `OPENAI_API_KEY` for LLM-based agent
3. **Build UI**: Create a web interface using Streamlit/Gradio
4. **Add Persistence**: Save/load FAISS index
5. **Deploy**: Containerize with Docker

## 📝 Interview Talking Points

This project demonstrates:

- **Hybrid Search**: Combining lexical + semantic retrieval
- **Neural Re-ranking**: Using cross-encoders for better precision
- **Query Understanding**: Intent detection and filter extraction
- **Agent Systems**: LLM-driven retrieval decisions
- **Production Patterns**: Modular, extensible architecture

## 🔗 Resources

- [LangChain Documentation](https://python.langchain.com/)
- [FAISS Documentation](https://faiss.ai/)
- [Sentence Transformers](https://www.sbert.net/)
- [BM25 Paper](https://en.wikipedia.org/wiki/Okapi_BM25)
