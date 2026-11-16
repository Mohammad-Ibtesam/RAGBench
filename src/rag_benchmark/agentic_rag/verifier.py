"""Answer verifier: factual consistency and citation audit (Milestone 12 Contract).

Authoritative contract: AGENTS.md Section 6 (M12).
Verifies that factual claims in draft answer are strictly supported by retrieved passages,
verifies citation validity against known passage IDs, and identifies contradictions or gaps.
"""

from __future__ import annotations

from rag_benchmark.llm.base import LLMClient
from rag_benchmark.schemas import (
    DraftAnswer,
    EvidenceBundle,
    QuestionPlan,
    VerificationResult,
)


def verify_answer(
    question: str,
    plan: QuestionPlan,
    draft: DraftAnswer,
    evidence: EvidenceBundle,
    llm: LLMClient,
) -> VerificationResult:
    """Verify factual claims in draft answer against retrieved evidence.

    Args:
        question: Original question.
        plan: QuestionPlan.
        draft: Generated DraftAnswer.
        evidence: Aggregated EvidenceBundle.
        llm: Language model client.

    Returns:
        VerificationResult with status (verified, needs_retrieval, cannot_verify).

    Raises:
        NotImplementedError: Stubbed until Milestone 12 implementation.
    """
    raise NotImplementedError(
        "M12 not implemented yet: verify_answer will audit factual support and citations."
    )
