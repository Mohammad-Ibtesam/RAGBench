"""Query rewriter for targeted retrieval retries (Milestone 10 Contract).

Authoritative contract: AGENTS.md Section 6 (M10).
Generates targeted queries focused specifically on missing information or newly
identified intermediate entities, filtering duplicates and empty queries.
"""

from __future__ import annotations

from rag_benchmark.llm.base import LLMClient
from rag_benchmark.schemas import EvidenceBundle


def rewrite_queries(
    question: str,
    missing_items: list[str],
    evidence: EvidenceBundle,
    llm: LLMClient,
) -> list[str]:
    """Generate targeted search queries for missing or insufficient evidence.

    Args:
        question: Original question.
        missing_items: List of missing facts or entity targets identified by evidence checker.
        evidence: Current evidence bundle with established entities.
        llm: Language model client.

    Returns:
        List of distinct, non-empty query strings.

    Raises:
        NotImplementedError: Stubbed until Milestone 10 implementation.
    """
    raise NotImplementedError(
        "M10 not implemented yet: rewrite_queries will generate targeted queries for missing items."
    )
