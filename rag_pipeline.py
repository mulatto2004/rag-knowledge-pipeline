"""
rag_pipeline.py
───────────────
RAG Knowledge Base Pipeline — Main Orchestrator
Author: Temitope Titus Mulatto

A production-style Retrieval-Augmented Generation (RAG) system that:
  1. Loads and chunks a business knowledge base (product docs, FAQs, policies)
  2. Embeds chunks into a persistent local vector store (ChromaDB)
  3. At query time: retrieves the most semantically relevant chunks
  4. Passes retrieved context + query to Claude for grounded answer generation
  5. Returns the answer with source citations and retrieval confidence scores

This pattern eliminates hallucination by grounding the LLM's responses
in verified documents — critical for customer support, legal, and compliance use cases.

Usage:
  # Interactive mode (default)
  python rag_pipeline.py

  # Single query mode
  python rag_pipeline.py --query "Can I get a refund after 14 days?"

  # Rebuild the vector index from scratch
  python rag_pipeline.py --rebuild

Requirements:
  pip install -r requirements.txt
  export ANTHROPIC_API_KEY="your-key-here"
"""

import argparse
import os
import time

import anthropic
from dotenv import load_dotenv

from knowledge_base import build_corpus
from retriever import Retriever
from generator import generate_answer

# ── Config ────────────────────────────────────────────────────────────────────

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise EnvironmentError(
        "ANTHROPIC_API_KEY not set.\n"
        "Run: export ANTHROPIC_API_KEY='your-key-here'"
    )

DOCS_FILE = "data/product_docs.json"
VECTOR_STORE_DIR = "./chroma_store"
TOP_K = 3  # Chunks retrieved per query


# ── Pipeline ──────────────────────────────────────────────────────────────────

def initialise_pipeline(rebuild: bool = False) -> tuple[Retriever, anthropic.Anthropic]:
    """
    Build or load the vector index and return the retriever + Claude client.

    On first run: embeds all documents and persists to disk (~5–10s).
    On subsequent runs: loads the existing index from disk (<1s).
    """
    print("\n── RAG Knowledge Base Pipeline ─────────────────────────")

    # Optionally wipe and rebuild the index
    if rebuild and os.path.exists(VECTOR_STORE_DIR):
        import shutil
        shutil.rmtree(VECTOR_STORE_DIR)
        print("[pipeline] Index cleared — rebuilding from scratch")

    retriever = Retriever(persist_dir=VECTOR_STORE_DIR)

    # Build index if empty
    if retriever.collection.count() == 0:
        chunks = build_corpus(DOCS_FILE)
        retriever.build_index(chunks)
    else:
        print(f"[pipeline] Loaded existing index ({retriever.collection.count()} chunks)")

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    print("[pipeline] Ready.\n")

    return retriever, client


def ask(query: str, retriever: Retriever, client: anthropic.Anthropic) -> dict:
    """
    Run a single query through the full RAG pipeline.

    Steps:
      1. Embed query and retrieve top-k semantically similar chunks
      2. Pass chunks + query to Claude for grounded generation
      3. Return structured result with answer, sources, and latency
    """
    start = time.time()

    # Step 1: Retrieve
    context_chunks = retriever.retrieve(query, top_k=TOP_K)

    # Step 2: Generate
    result = generate_answer(query, context_chunks, client)

    result["latency_s"] = round(time.time() - start, 3)
    result["query"] = query

    return result


def print_result(result: dict):
    """Pretty-print a single query result."""
    print(f"\n{'─' * 55}")
    print(f"  Q: {result['query']}")
    print(f"{'─' * 55}")
    print(f"\n{result['answer']}\n")
    print(f"  Sources : {' · '.join(result['sources_used']) or 'None'}")
    print(f"  Retrieval confidence : {result['top_similarity']:.2f}  |  Latency: {result['latency_s']}s")
    print(f"{'─' * 55}\n")


# ── Entry Points ──────────────────────────────────────────────────────────────

def run_single_query(query: str, rebuild: bool = False):
    retriever, client = initialise_pipeline(rebuild=rebuild)
    result = ask(query, retriever, client)
    print_result(result)


def run_interactive(rebuild: bool = False):
    """REPL loop — ask questions until the user types 'exit'."""
    retriever, client = initialise_pipeline(rebuild=rebuild)

    print("Ask anything about the product knowledge base.")
    print("Type 'exit' to quit.\n")

    demo_questions = [
        "Can I get a refund if I cancel after 14 days?",
        "Why am I getting a 401 error on the API?",
        "How many users can I add on the Pro plan?",
        "Do you offer a discount for non-profits?",
    ]

    print("── Sample questions to try ──────────────────────────────")
    for q in demo_questions:
        print(f"  • {q}")
    print("─────────────────────────────────────────────────────────\n")

    while True:
        try:
            query = input("Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            print("Exiting.")
            break

        result = ask(query, retriever, client)
        print_result(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Knowledge Base Pipeline")
    parser.add_argument("--query", type=str, help="Run a single query and exit")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Wipe and rebuild the vector index from scratch",
    )
    args = parser.parse_args()

    if args.query:
        run_single_query(args.query, rebuild=args.rebuild)
    else:
        run_interactive(rebuild=args.rebuild)
