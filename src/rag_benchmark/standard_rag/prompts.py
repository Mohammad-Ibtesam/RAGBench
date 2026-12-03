"""Prompt builder for Standard RAG pipeline (Milestone 7 Contract).

Authoritative contract: AGENTS.md Section 6 (M7) and Section 11.
Instructs the model to answer strictly from supplied passages and cite passage IDs.
"""

from __future__ import annotations

from rag_benchmark.schemas import Passage

STANDARD_RAG_SYSTEM_PROMPT = """
<SYSTEM_ROLE>
You are an expert question-answering assistant.
</SYSTEM_ROLE>

<INSTRUCTIONS>
1. Answer the user's <QUESTION> using ONLY the provided <CONTEXT>.
2. Do not guess or extrapolate beyond what is directly supported by the <CONTEXT>.
3. If the <CONTEXT> does not contain sufficient information to answer the <QUESTION>, state: "Insufficient evidence."
4. At the end of your answer, always cite the Passage ID(s) that support your answer in brackets. For example: "[Passage: 4][Passage: 5]".
</INSTRUCTIONS>
"""


def build_standard_rag_prompt(
    question: str, passages: list[Passage]
) -> list[dict[str, str]]:
    """Construct chat messages for single-pass Standard RAG generation.
    Args:
        question: User question text.
        passages: Top-k retrieved candidate passages for this question.
    Returns: List of message dicts formatted for LLMClient.generate.
    """
    context_blocks = []
    for p in passages:
        context_blocks.append(f"[Passage: {p.passage_id}]\n<TITLE>\n{p.title}\n</TITLE>\n<TEXT>\n{p.text}\n</TEXT>\n")
    context_str = "\n\n".join(context_blocks) if context_blocks else "No passages retrieved."

    user_content = (
        f"<CONTEXT>\n{context_str}\n</CONTEXT>\n\n\n"
        f"<QUESTION>\n{question}\n</QUESTION>\n\n\n"
        "Answer: "
    )

    return [
        {"role": "system", "content": STANDARD_RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
