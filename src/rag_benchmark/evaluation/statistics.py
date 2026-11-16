"""Paired statistical analysis and hypothesis testing (Milestone 16 Contract).

Authoritative contract: AGENTS.md Section 6 (M16) and Section 3.4.
Provides paired bootstrap confidence intervals for metric deltas (Agentic - Standard)
and McNemar's test for paired classification correctness contingency tables.
"""

from __future__ import annotations

from typing import Any


def paired_bootstrap_ci(
    standard_scores: list[float],
    agentic_scores: list[float],
    num_bootstrap: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Compute paired bootstrap confidence interval for score differences.

    Args:
        standard_scores: Per-example scores for Standard RAG.
        agentic_scores: Per-example scores for Agentic RAG (aligned by example_id).
        num_bootstrap: Number of bootstrap resamples. Defaults to 1000.
        seed: Random seed for reproducibility. Defaults to 42.
        confidence_level: Confidence level (e.g. 0.95 for 95% CI).

    Returns:
        Dictionary with mean_delta, ci_lower, ci_upper, p_value.

    Raises:
        ValueError: If list lengths do not match or lists are empty.
        NotImplementedError: Stubbed until Milestone 16 implementation.
    """
    if len(standard_scores) != len(agentic_scores):
        raise ValueError(
            f"Mismatched paired scores: standard has {len(standard_scores)}, "
            f"agentic has {len(agentic_scores)}"
        )
    if not standard_scores:
        raise ValueError("Scores list cannot be empty")

    raise NotImplementedError(
        "M16 not implemented yet: paired_bootstrap_ci will compute bootstrap confidence intervals."
    )


def mcnemar_test(
    standard_correct: list[bool],
    agentic_correct: list[bool],
) -> dict[str, Any]:
    """Perform McNemar's test on paired binary correctness outcomes.

    Constructs 2x2 contingency table:
    - b: Standard correct, Agentic incorrect (Standard win)
    - c: Standard incorrect, Agentic correct (Agentic win)

    Args:
        standard_correct: Boolean correctness list for Standard RAG.
        agentic_correct: Boolean correctness list for Agentic RAG.

    Returns:
        Dictionary with contingency_table, chi2_statistic, p_value, and conclusion.

    Raises:
        ValueError: If list lengths do not match or are empty.
        NotImplementedError: Stubbed until Milestone 16 implementation.
    """
    if len(standard_correct) != len(agentic_correct):
        raise ValueError("Input lists must have identical lengths for paired McNemar test")
    if not standard_correct:
        raise ValueError("Correctness list cannot be empty")

    raise NotImplementedError(
        "M16 not implemented yet: mcnemar_test will compute McNemar test statistic."
    )
