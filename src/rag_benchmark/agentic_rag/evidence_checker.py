"""Evidence retrieval and sufficiency checking (Milestone 9 Contract).

Authoritative contract: AGENTS.md Section 6 (M9).
Executes retrieval for planned sub-questions, aggregates and deduplicates passages,
and evaluates whether retrieved text factually supports each information need.
"""

from __future__ import annotations

from rag_benchmark.llm.base import LLMClient
from rag_benchmark.retrieval.retriever import Retriever
from rag_benchmark.schemas import (
    EvidenceBundle,
    EvidenceCheckResult,
    QuestionInput,
    QuestionPlan,
)


def retrieve_for_plan(
    question_input: QuestionInput,
    plan: QuestionPlan,
    retriever: Retriever,
    k: int = 5,
    round_number: int = 1,
) -> EvidenceBundle:
    """Retrieve candidate passages for each sub-question in the plan.

    Args:
        question_input: Runtime question container.
        plan: Decomposed sub-questions plan.
        retriever: Passage retriever instance.
        k: Maximum passages per sub-question.
        round_number: Current retrieval round.

    Returns:
        EvidenceBundle containing grouped results and deduplicated passages.

    Raises:
        NotImplementedError: Stubbed until Milestone 9 implementation.
    """
    raise NotImplementedError(
        "M9 not implemented yet: retrieve_for_plan will search passages for each sub-question."
    )


def check_evidence(
    question: str,
    plan: QuestionPlan,
    evidence: EvidenceBundle,
    llm: LLMClient,
) -> EvidenceCheckResult:
    """Assess whether retrieved evidence factually supports all planned sub-questions.

    Args:
        question: Original user question.
        plan: QuestionPlan.
        evidence: Current EvidenceBundle.
        llm: Language model client.

    Returns:
        EvidenceCheckResult containing per-sub-question statuses and missing information.

    Raises:
        NotImplementedError: Stubbed until Milestone 9 implementation.
    """
    raise NotImplementedError(
        "M9 not implemented yet: check_evidence will verify factual support for each sub-question."
    )
