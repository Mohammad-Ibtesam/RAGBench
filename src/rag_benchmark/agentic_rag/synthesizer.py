"""Answer synthesizer: combining evidence into cited answers (Milestone 11 Contract).

Authoritative contract: AGENTS.md Section 6 (M11).
Synthesizes concise responses grounded strictly in retrieved candidate evidence,
with explicit passage ID citations and structured uncertainty when evidence is incomplete.
"""

from __future__ import annotations

from rag_benchmark.llm.base import LLMClient
from rag_benchmark.schemas import DraftAnswer, EvidenceBundle, QuestionPlan


def synthesize_answer(
    question: str,
    plan: QuestionPlan,
    evidence: EvidenceBundle,
    llm: LLMClient,
) -> DraftAnswer:
    """Synthesize an answer from retrieved evidence and plan.

    Args:
        question: Original question.
        plan: Executed QuestionPlan.
        evidence: Aggregated EvidenceBundle.
        llm: Language model client.

    Returns:
        DraftAnswer with answer text, cited passage IDs, and partial flags.

    Raises:
        NotImplementedError: Stubbed until Milestone 11 implementation.
    """
    raise NotImplementedError(
        "M11 not implemented yet: synthesize_answer will combine evidence into a cited answer."
    )
