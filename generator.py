"""
generator.py
────────────
RAG answer generator using Claude.

Takes a user query + retrieved context chunks and constructs a grounded
prompt that forces the model to answer from the retrieved evidence only —
preventing hallucination by design.

This is the core RAG pattern:
  retrieved_context + user_query → grounded_answer + citations
"""

import anthropic

MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 400


def build_rag_prompt(query: str, context_chunks: list[dict]) -> str:
    """
    Construct the user-turn prompt by injecting retrieved context.

    The context block follows the XML-tagging pattern which Claude
    is specifically trained to respect — it reliably limits responses
    to the provided evidence.
    """
    context_block = "\n\n".join(
        f"[Source {i+1}: {chunk['title']}]\n{chunk['text']}"
        for i, chunk in enumerate(context_chunks)
    )

    return f"""Use ONLY the information in the sources below to answer the question.
If the answer is not contained in the sources, say: "I don't have that information in my knowledge base."
Do not make up information. Cite the source title when referencing specific details.

<sources>
{context_block}
</sources>

Question: {query}"""


SYSTEM_PROMPT = """You are a precise, helpful knowledge base assistant.
Your job is to answer questions accurately using only the provided source documents.
Be concise and direct. Always cite which source your answer comes from.
If a question has multiple parts, address each part clearly."""


def generate_answer(
    query: str,
    context_chunks: list[dict],
    client: anthropic.Anthropic,
) -> dict:
    """
    Generate a grounded answer from retrieved context.

    Returns a dict with:
      - answer       : The generated response text
      - sources_used : Titles of the context chunks passed to the model
      - top_similarity: Highest similarity score among retrieved chunks
                        (proxy for retrieval confidence)
    """
    if not context_chunks:
        return {
            "answer": "No relevant documents found in the knowledge base for this query.",
            "sources_used": [],
            "top_similarity": 0.0,
        }

    prompt = build_rag_prompt(query, context_chunks)

    message = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )

    return {
        "answer": message.content[0].text,
        "sources_used": list({c["title"] for c in context_chunks}),
        "top_similarity": max(c["similarity"] for c in context_chunks),
    }
