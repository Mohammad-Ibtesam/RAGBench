"""Agent planner: question classification and decomposition (Milestone 8 Contract).

Authoritative contract: AGENTS.md Section 6 (M8).
Decomposes complex multi-hop/comparison questions into focused sub-questions
while keeping simple lookup questions intact (1 sub-question).
Enforces maximum sub-question limit and validates structured output.
"""

from __future__ import annotations

from rag_benchmark.llm.base import LLMClient
from rag_benchmark.schemas import QuestionPlan


def plan_question(
    question: str,
    llm: LLMClient,
    max_sub_questions: int = 6,
) -> QuestionPlan:
    """Analyze question and produce a structured QuestionPlan.

    Args:
        question: User question text.
        llm: Language model client.
        max_sub_questions: Upper bound on decomposed sub-questions.

    Returns:
        Validated QuestionPlan.

    Raises:
        ValueError: If question is empty or max_sub_questions < 1.
        NotImplementedError: Stubbed until Milestone 8 implementation.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if max_sub_questions < 1:
        raise ValueError(f"max_sub_questions must be at least 1, got {max_sub_questions}")

    raise NotImplementedError(
        "M8 not implemented yet: plan_question will generate and validate structured plan."
    )
