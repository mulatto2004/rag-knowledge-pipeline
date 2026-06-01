# RAG Knowledge Base Pipeline

A production-style **Retrieval-Augmented Generation (RAG)** system that answers questions from a business knowledge base — grounding every LLM response in verified documents to eliminate hallucination.

Built to demonstrate the RAG architecture pattern behind real-world AI customer support deployments.

---

## How It Works

```
User Query
    │
    ▼
[Retriever] ── Embed query → Semantic search → Top-3 relevant chunks
    │
    ▼
[Generator] ── Inject chunks as context → Claude generates grounded answer
    │
    ▼
Answer + Source Citations + Retrieval Confidence Score
```

### The RAG Pattern

Standard LLMs answer from training data — which can be outdated, hallucinated, or generic. RAG fixes this:

1. **Index build time**: Source documents are split into chunks, embedded into vectors, and stored in ChromaDB (a local vector database)
2. **Query time**: The user's question is embedded, and the most semantically similar chunks are retrieved
3. **Generation**: Those chunks are injected into the Claude prompt as context — the model is instructed to answer *only* from the provided evidence

This is the same architecture used in enterprise knowledge bases, AI-powered customer support systems, and document Q&A tools.

---

## Project Structure

```
rag-knowledge-pipeline/
├── rag_pipeline.py      # Main orchestrator — run this
├── knowledge_base.py    # Document loader and text chunker
├── retriever.py         # ChromaDB vector store + semantic search
├── generator.py         # Claude RAG prompt builder + answer generator
├── data/
│   └── product_docs.json  # Sample knowledge base (8 business documents)
├── requirements.txt
├── .gitignore
└── chroma_store/        # Auto-created: persisted vector index
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **First run note**: ChromaDB downloads a ~45MB local embedding model (all-MiniLM-L6-v2) on first use. This happens once and is cached.

### 2. Add your API key

```bash
export ANTHROPIC_API_KEY="your-key-here"
```

Or create a `.env` file:
```
ANTHROPIC_API_KEY=your-key-here
```

### 3. Run (interactive mode)

```bash
python rag_pipeline.py
```

### 4. Or run a single query

```bash
python rag_pipeline.py --query "Can I get a refund after 14 days?"
```

### 5. Rebuild the index after adding new documents

```bash
python rag_pipeline.py --rebuild
```

---

## Sample Session

```
── RAG Knowledge Base Pipeline ─────────────────────────
[pipeline] Loaded existing index (22 chunks)
[pipeline] Ready.

── Sample questions to try ──────────────────────────────
  • Can I get a refund if I cancel after 14 days?
  • Why am I getting a 401 error on the API?
  • How many users can I add on the Pro plan?
  • Do you offer a discount for non-profits?
─────────────────────────────────────────────────────────

Your question: Do you offer a discount for non-profits?

───────────────────────────────────────────────────────────
  Q: Do you offer a discount for non-profits?
───────────────────────────────────────────────────────────

Yes. Registered non-profit organisations are eligible for a 30%
discount on any plan (Source: Non-Profit and Educational Discounts).
To apply, submit your charity registration number via the Discount
Application form in Account Settings. Applications are reviewed
within 5 business days.

  Sources : Non-Profit and Educational Discounts · Subscription Plans Overview
  Retrieval confidence : 0.87  |  Latency: 1.34s
───────────────────────────────────────────────────────────
```

---

## Architecture Notes

| Component | Technology | Production Alternative |
|---|---|---|
| Vector store | ChromaDB (local) | Pinecone, Weaviate, pgvector |
| Embeddings | all-MiniLM-L6-v2 (local) | OpenAI text-embedding-3-small |
| Generation | Claude Haiku (Anthropic) | Claude Opus, GPT-4o |
| Chunking | Fixed-window with overlap | Semantic chunking, recursive splitter |

### Extending This Pipeline

- **Swap the knowledge base**: Replace `data/product_docs.json` with your own documents
- **Add PDF ingestion**: Use `pypdf` or `pdfplumber` to extract text before chunking
- **Add a web UI**: Wrap `rag_pipeline.py` in a FastAPI app + simple HTML frontend
- **Add conversation memory**: Store chat history and pass it with each query for multi-turn dialogue
- **Deploy to production**: Containerise with Docker and deploy to any cloud provider

---

## About

Built by **Temitope Titus Mulatto** — AI Product Strategist & LLM Engineer with 3+ years deploying production AI automation across 25+ client businesses.

[LinkedIn](https://linkedin.com/in/temitope-mulatto-aab224404)
