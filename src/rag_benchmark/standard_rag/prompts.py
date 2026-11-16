"""Prompt builder for Standard RAG pipeline (Milestone 7 Contract).

Authoritative contract: AGENTS.md Section 6 (M7) and Section 11.
Instructs the model to answer strictly from supplied passages and cite passage IDs.
"""

from __future__ import annotations

from rag_benchmark.schemas import Passage

STANDARD_RAG_SYSTEM_PROMPT = """You are a precise question-answering assistant.
Answer the user's question using ONLY the provided candidate passages.
Do not guess or extrapolate beyond what is directly supported by the text.
If the passages do not contain sufficient information to answer the question, state: "Insufficient evidence."
Always cite the Passage ID(s) that support your answer in brackets, e.g. [Passage: <passage_id>].
"""


def build_standard_rag_prompt(
    question: str, passages: list[Passage]
) -> list[dict[str, str]]:
    """Construct chat messages for single-pass Standard RAG generation.

    Args:
        question: User question text.
        passages: Top-k retrieved candidate passages for this question.

    Returns:
        List of message dicts formatted for LLMClient.generate.
    """
    context_blocks = []
    for p in passages:
        context_blocks.append(f"[Passage: {p.passage_id}]\nTitle: {p.title}\n{p.text}")
    context_str = "\n\n".join(context_blocks) if context_blocks else "No passages retrieved."

    user_content = (
        f"Context Passages:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        "Answer (citing supporting Passage IDs):"
    )

    return [
        {"role": "system", "content": STANDARD_RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
