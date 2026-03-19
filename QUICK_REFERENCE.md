# Advanced RAG + AI Agent - Quick Reference

## 🚀 Quick Start

```bash
# Basic query
python -m src.main "Best laptops under 60000 for coding"

# Verbose mode (see agent decisions)
python -m src.main "Best laptops under 60000" --verbose

# JSON output
python -m src.main "gaming laptops" --json

# With LLM agent (requires OPENAI_API_KEY)
export OPENAI_API_KEY="sk-..."
python -m src.main "best phone for photography" --use-llm-agent
```

## 📦 Product Dataset

### Laptops (6 products)
| Product | Price | Category |
|---------|-------|----------|
| Acer Aspire 5 | ₹44,990 | Budget, Student |
| ASUS TUF A15 | ₹74,990 | Gaming, Budget |
| HP Pavilion Plus 14 | ₹89,990 | Mid-range, OLED |
| MacBook Air M2 | ₹1,04,900 | Premium, Ultraportable |
| Lenovo Legion 5 Pro | ₹1,19,990 | Gaming, Performance |
| Dell XPS 15 | ₹1,45,990 | Premium, Business |

### Phones (5 products)
| Product | Price | Category |
|---------|-------|----------|
| Nothing Phone (2a) | ₹25,999 | Mid-range, Design |
| Redmi Note 13 Pro+ | ₹33,999 | Mid-range, Camera |
| OnePlus 12 | ₹64,999 | Flagship, Value |
| Pixel 8 Pro | ₹1,06,999 | Premium, AI |
| Samsung S24 Ultra | ₹1,29,999 | Premium, Flagship |

## 🧪 Test Queries

```bash
# Budget filtering
python -m src.main "laptops under 50000" --verbose

# Use-case based
python -m src.main "best laptop for coding and gaming" --verbose

# Comparison
python -m src.main "compare Samsung and OnePlus phones" --verbose

# Photography focus
python -m src.main "best phone for photography under 60000" --verbose

# Gaming specific
python -m src.main "gaming laptops with good GPU" --verbose
```

## 📁 File Structure

```
RAG/
├── src/rag/
│   ├── agent.py              # AI Agent for strategy decisions
│   ├── advanced_pipeline.py  # Complete RAG pipeline
│   ├── embeddings.py         # Embedding model wrapper
│   ├── hybrid_retriever.py   # BM25 + FAISS hybrid search
│   ├── reranker.py           # Cross-encoder + MMR
│   ├── chunking.py           # Document chunking
│   ├── indexer.py            # TF-IDF indexing
│   ├── retriever.py          # Original TF-IDF retriever
│   ├── generator.py          # Answer generation
│   └── pipeline.py           # Original simple pipeline
├── data/products/            # Product dataset (11 products)
├── main.py                   # CLI entry point
└── test_advanced_rag.py      # Demo script
```

## 🔧 CLI Options

| Option | Description | Default |
|--------|-------------|---------|
| `question` | Query text (required) | - |
| `--docs-dir` | Documents directory | `data/products` |
| `--simple` | Use original RAG | False |
| `--use-llm-agent` | Use LLM agent | False |
| `--no-rerank` | Disable re-ranking | False |
| `--no-filters` | Disable filters | False |
| `--top-k` | Number of results | 5 |
| `--verbose` | Detailed output | False |
| `--json` | JSON output | False |

## 🎯 Agent Capabilities

### Intent Detection
- `comparison` - "compare X vs Y"
- `recommendation` - "best X for Y"
- `information` - "what is X"
- `filtering` - "under X price"

### Filter Extraction
- **Price**: max, min, range
- **Category**: laptops, phones, gaming, etc.
- **Brand**: Samsung, Dell, Apple, etc.

### Strategy Selection
- **Retrieval**: keyword, vector, or hybrid
- **Re-ranking**: none, cross_encoder, mmr, ensemble
- **Alpha**: weight for vector search (0.0-1.0)

## 📊 Sample Output

```
============================================================
🤖 AGENT DECISION
============================================================
Intent: recommendation
Retrieval: hybrid (alpha=0.5)
Re-ranking: ensemble
Top-K: 7
Filters: {'price': {'max': 60000.0}, 'category': ['laptops']}

============================================================
📦 ANSWER
============================================================
**My Recommendations:**

1. **ASUS TUF Gaming A15** - Rank #1
2. **Acer Aspire 5** - Rank #2

**Top Pick:** ASUS TUF Gaming A15
```

## 🔬 Key APIs

### Build Pipeline
```python
from src.rag.advanced_pipeline import build_advanced_rag

pipeline = build_advanced_rag(
    documents_dir=Path("data/products"),
    use_llm_agent=False,
    use_reranking=True,
)
```

### Query
```python
response = pipeline.query("Best laptops under 60000")
print(response.answer)
print(response.results)
print(response.agent_decision)
```

### Custom Retrieval
```python
from src.rag.hybrid_retriever import RetrievalStrategy

strategy = RetrievalStrategy(
    method="hybrid",
    alpha=0.7,  # More weight on vector
    top_k=10,
)
```

## 🎓 Interview Points

✅ Hybrid search (BM25 + FAISS)
✅ Cross-encoder re-ranking
✅ Query intent detection
✅ Filter extraction
✅ Agent-based retrieval
✅ Modular architecture
✅ Production-ready code

## 📚 Documentation

- `README.md` - Main documentation
- `ADVANCED_RAG_GUIDE.md` - Detailed learning guide
- `test_advanced_rag.py` - Demo script

## 🔗 Next Steps

1. **Add more products** → Edit `data/products/`
2. **Enable LLM agent** → Set `OPENAI_API_KEY`
3. **Build UI** → Use Streamlit/Gradio
4. **Deploy** → Docker + cloud
