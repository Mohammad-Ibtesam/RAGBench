"""Efficiency and computational cost metrics (Milestone 14 Contract).

Authoritative contract: AGENTS.md Section 6 (M14) and Section 10.
Aggregates operational costs: latency, retrieval calls, LLM calls,
unique passages retrieved, and token usage across benchmark runs.
"""

from __future__ import annotations

from typing import Any

from rag_benchmark.schemas import RAGRunResult


def calculate_efficiency_metrics(run_results: list[RAGRunResult]) -> dict[str, Any]:
    """Aggregate latency, call counts, and token consumption across results.

    Args:
        run_results: List of RAGRunResult items from a system run.

    Returns:
        Dictionary of aggregated efficiency metrics.

    Raises:
        NotImplementedError: Stubbed until Milestone 14 implementation.
    """
    raise NotImplementedError(
        "M14 not implemented yet: calculate_efficiency_metrics will aggregate efficiency metrics."
    )
