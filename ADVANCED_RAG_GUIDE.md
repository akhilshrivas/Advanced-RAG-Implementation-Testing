# Advanced RAG + AI Agent - Learning Guide

## 📚 What You Built

You've built a **production-ready RAG system** with advanced features that companies actually use:

### Core Components

1. **AI Agent** (`src/rag/agent.py`)
   - Analyzes user queries
   - Detects intent (comparison, recommendation, information, filtering)
   - Extracts filters (price, category, brand)
   - Decides optimal retrieval strategy

2. **Hybrid Retriever** (`src/rag/hybrid_retriever.py`)
   - BM25 for keyword search
   - FAISS for vector search
   - Weighted combination of both

3. **Re-ranker** (`src/rag/reranker.py`)
   - Cross-encoder for fine-grained relevance
   - MMR (Maximal Marginal Relevance) for diversity
   - Ensemble combining both

4. **Advanced Pipeline** (`src/rag/advanced_pipeline.py`)
   - Orchestrates all components
   - Applies filters
   - Generates contextual answers

## 🎯 Key Concepts

### 1. Hybrid Search

**Why?** Neither keyword nor vector search is perfect alone.

| Method | Strengths | Weaknesses |
|--------|-----------|------------|
| BM25 | Exact matches, fast | No semantic understanding |
| Vector | Semantic understanding | May miss exact terms |

**Solution:** Combine both with weighted scoring:
```python
combined_score = (1 - alpha) * bm25_score + alpha * vector_score
```

### 2. Re-ranking

**Why?** Initial retrieval optimizes for speed, not precision.

**Approach:**
1. Retrieve top-K candidates quickly (hybrid)
2. Re-rank with slower but more accurate model (cross-encoder)
3. Add diversity with MMR

**Cross-Encoder vs Bi-Encoder:**
- **Bi-Encoder** (embedding model): Fast, encodes once
- **Cross-Encoder**: Slower, but more accurate (sees query + doc together)

### 3. Query Analysis

**Intent Detection:**
```python
INTENT_KEYWORDS = {
    "comparison": ["compare", "vs", "better", "which"],
    "recommendation": ["best", "recommend", "top"],
    "information": ["what", "how", "why"],
    "filtering": ["under", "below", "cheap"],
}
```

**Filter Extraction:**
```python
# Price patterns
r"under\s*[\$]?(\d+(?:,\d{3})*)"  # "under 60000"
r"[\$]?(\d+)\s*to\s*[\$]?(\d+)"   # "50000 to 80000"
```

### 4. Agent-Based Retrieval

**Rule-based Agent:**
- Fast, deterministic
- Good for common patterns
- Easy to debug

**LLM-based Agent:**
- More flexible
- Handles edge cases better
- Requires API key

## 📊 Architecture Flow

```
User Query: "Best laptops under 60000 for coding"
    ↓
┌─────────────────────────────────────┐
│ AI Agent                            │
│ - Intent: recommendation            │
│ - Filters: price<60000, category=laptop │
│ - Strategy: hybrid (α=0.5)          │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ Hybrid Retrieval                    │
│ - BM25: keyword matching            │
│ - FAISS: semantic search            │
│ - Combined: 10 candidates           │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ Re-ranking                          │
│ - Cross-encoder scores              │
│ - MMR for diversity                 │
│ - Top 5 final results               │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ Answer Generation                   │
│ - Format based on intent            │
│ - Include product details           │
│ - Add recommendations               │
└─────────────────────────────────────┘
    ↓
Final Answer
```

## 🔬 Experiment Ideas

### 1. Compare Retrieval Methods

```bash
# Keyword only
python -m src.main "gaming laptop" --verbose

# Vector only (modify code to set alpha=1.0)

# Hybrid (default)
python -m src.main "gaming laptop" --verbose
```

### 2. Test Re-ranking Impact

```bash
# Without re-ranking
python -m src.main "best phone" --no-rerank --verbose

# With re-ranking
python -m src.main "best phone" --verbose
```

### 3. Analyze Filter Extraction

```bash
# Price filter
python -m src.main "laptops under 50000" --json | jq .agent_decision.extracted_filters

# Category + brand
python -m src.main "Samsung phones" --json | jq .agent_decision.extracted_filters
```

## 💡 Interview Talking Points

### When asked about RAG:

1. **Retrieval Quality**
   - "I implemented hybrid search combining BM25 and FAISS"
   - "This handles both exact keyword matches and semantic similarity"

2. **Re-ranking**
   - "I added cross-encoder re-ranking for better precision"
   - "MMR ensures diverse results, not just similar chunks"

3. **Query Understanding**
   - "Built an AI agent that analyzes intent"
   - "Automatically extracts filters like price, category, brand"

4. **Scalability**
   - "FAISS enables efficient similarity search at scale"
   - "Modular design allows swapping components"

### Code Examples to Discuss

**Hybrid Search Implementation:**
```python
# Show hybrid_retriever.py - the search() method
# Explain how BM25 and FAISS scores are normalized and combined
```

**Agent Decision Logic:**
```python
# Show agent.py - _rule_based_decide()
# Explain intent detection and strategy selection
```

**Re-ranking with Cross-Encoder:**
```python
# Show reranker.py - CrossEncoderReranker
# Explain why cross-encoders are more accurate than bi-encoders
```

## 🚀 Next Steps

### 1. Add Your Own Data
```bash
# Replace data/products/ with your documents
# Update parse_product_metadata() for your schema
```

### 2. Enable LLM Agent
```bash
export OPENAI_API_KEY="sk-..."
python -m src.main "query" --use-llm-agent
```

### 3. Build a UI
```python
# Use Streamlit or Gradio
import streamlit as st
# Create web interface for your RAG system
```

### 4. Add Persistence
```python
# Save FAISS index
faiss.write_index(index, "products.index")
# Load later
index = faiss.read_index("products.index")
```

### 5. Deploy
```bash
# Dockerize
docker build -t rag-agent .
# Deploy to cloud
```

## 📖 Further Reading

1. **Hybrid Search**
   - [BM25 Wikipedia](https://en.wikipedia.org/wiki/Okapi_BM25)
   - [FAISS GitHub](https://github.com/facebookresearch/faiss)

2. **Re-ranking**
   - [Cross-Encoders vs Bi-Encoders](https://www.sbert.net/examples/applications/retrieve-rerank/README.html)

3. **RAG Systems**
   - [LangChain RAG Guide](https://python.langchain.com/docs/use_cases/question_answering/)
   - [LlamaIndex RAG](https://docs.llamaindex.ai/en/stable/module_guides/querying/)

## 🎓 What This Demonstrates

✅ **System Design**: Modular, extensible architecture
✅ **ML Engineering**: Combining multiple ML techniques
✅ **Production Thinking**: Caching, filtering, error handling
✅ **AI Integration**: LLM + traditional ML + rules
✅ **Full Stack**: From embeddings to CLI interface

This is **exactly** what companies building RAG systems need!
