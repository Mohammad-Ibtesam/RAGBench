"""Retrieval and supporting-fact evaluation metrics (Milestone 14 Contract).

Authoritative contract: AGENTS.md Section 6 (M14).
Evaluates precision, recall, and F1 over HotpotQA ground-truth supporting facts
by matching retrieved passage titles against annotated supporting documents.
"""

from __future__ import annotations

from typing import Any

from rag_benchmark.schemas import Passage, SupportingFact


def supporting_fact_metrics(
    retrieved_passages: list[str] | list[Passage],
    gold_supporting_facts: list[SupportingFact],
    passage_metadata_map: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute precision, recall, and F1 over supporting facts / articles.

    Args:
        retrieved_passages: List of passage IDs or Passage objects retrieved.
        gold_supporting_facts: Annotated ground truth supporting facts for this question.
        passage_metadata_map: Optional mapping of passage_id to metadata.

    Returns:
        Dictionary with supporting_fact_precision, supporting_fact_recall, and supporting_fact_f1.

    Raises:
        NotImplementedError: Stubbed until Milestone 14 implementation.
    """
    raise NotImplementedError(
        "M14 not implemented yet: supporting_fact_metrics will compute supporting-fact precision/recall."
    )
