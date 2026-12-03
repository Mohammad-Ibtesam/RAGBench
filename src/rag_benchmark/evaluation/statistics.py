"""Paired statistical analysis and hypothesis testing (Milestone 16 Contract).

Authoritative contract: AGENTS.md Section 6 (M16) and Section 3.4.
Provides paired bootstrap confidence intervals for metric deltas (Agentic - Standard)
and McNemar's test for paired classification correctness contingency tables.
"""

from __future__ import annotations

import math
import random
from typing import Any


def _validate_scores(standard_scores: list[float], agentic_scores: list[float]) -> None:
    if len(standard_scores) != len(agentic_scores):
        raise ValueError(
            f"Mismatched paired scores: standard has {len(standard_scores)}, "
            f"agentic has {len(agentic_scores)}"
        )
    if not standard_scores:
        raise ValueError("Scores list cannot be empty")
    for label, scores in (
        ("standard_scores", standard_scores),
        ("agentic_scores", agentic_scores),
    ):
        for index, value in enumerate(scores):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"{label}[{index}] must be a finite numeric score, got {value!r}."
                )


def _quantile(sorted_values: list[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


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

    The bootstrap resamples paired example indices, preserving the pairing.
    ``p_value`` is the two-sided tail proportion of the centered bootstrap
    distribution, using a plus-one correction.

    Raises:
        ValueError: If inputs, iteration count, seed, or confidence are invalid.
    """
    _validate_scores(standard_scores, agentic_scores)
    if isinstance(num_bootstrap, bool) or not isinstance(num_bootstrap, int):
        raise ValueError(
            f"num_bootstrap must be a positive integer, got {num_bootstrap!r}."
        )
    if num_bootstrap <= 0:
        raise ValueError(
            f"num_bootstrap must be a positive integer, got {num_bootstrap!r}."
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not math.isfinite(confidence_level)
        or not 0.0 < confidence_level < 1.0
    ):
        raise ValueError(
            f"confidence_level must be strictly between 0 and 1, got {confidence_level!r}."
        )

    deltas = [
        float(agentic) - float(standard)
        for standard, agentic in zip(standard_scores, agentic_scores)
    ]
    mean_delta = sum(deltas) / len(deltas)
    rng = random.Random(seed)
    bootstrap_means = [
        sum(rng.choice(deltas) for _ in deltas) / len(deltas)
        for _ in range(num_bootstrap)
    ]
    bootstrap_means.sort()
    alpha = 1.0 - confidence_level
    centered_deltas = [value - mean_delta for value in bootstrap_means]
    extreme_count = sum(
        abs(value) >= abs(mean_delta) for value in centered_deltas
    )
    p_value = (extreme_count + 1) / (num_bootstrap + 1)

    return {
        "mean_delta": mean_delta,
        "ci_lower": _quantile(bootstrap_means, alpha / 2.0),
        "ci_upper": _quantile(bootstrap_means, 1.0 - alpha / 2.0),
        "confidence_level": float(confidence_level),
        "num_bootstrap": num_bootstrap,
        "seed": seed,
        "p_value": p_value,
        "p_value_method": "two-sided centered paired-bootstrap tail proportion",
    }


def _binomial_two_sided_p_value(smaller_count: int, trials: int) -> float:
    if trials == 0:
        return 1.0
    tail = sum(math.comb(trials, index) for index in range(smaller_count + 1))
    return min(1.0, 2.0 * tail / (2**trials))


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

    Uses the exact two-sided binomial test for discordant pairs, avoiding the
    large-sample chi-square approximation. The continuity-corrected statistic
    is also returned for reference.

    Raises:
        ValueError: If list lengths do not match, are empty, or contain
            non-boolean values.
    """
    if len(standard_correct) != len(agentic_correct):
        raise ValueError("Input lists must have identical lengths for paired McNemar test")
    if not standard_correct:
        raise ValueError("Correctness list cannot be empty")

    if any(type(value) is not bool for value in standard_correct + agentic_correct):
        raise ValueError("Correctness inputs must contain only bool values.")

    both_correct = sum(s and a for s, a in zip(standard_correct, agentic_correct))
    standard_only = sum(s and not a for s, a in zip(standard_correct, agentic_correct))
    agentic_only = sum(not s and a for s, a in zip(standard_correct, agentic_correct))
    both_incorrect = sum(not s and not a for s, a in zip(standard_correct, agentic_correct))
    discordant = standard_only + agentic_only
    statistic = (
        max(0, abs(standard_only - agentic_only) - 1) ** 2 / discordant
        if discordant
        else 0.0
    )
    p_value = _binomial_two_sided_p_value(
        min(standard_only, agentic_only),
        discordant,
    )

    return {
        "contingency_table": [
            [both_correct, standard_only],
            [agentic_only, both_incorrect],
        ],
        "both_correct": both_correct,
        "standard_only_correct": standard_only,
        "agentic_only_correct": agentic_only,
        "both_incorrect": both_incorrect,
        "discordant_pairs": discordant,
        "chi2_statistic": statistic,
        "p_value": p_value,
        "test_method": "exact two-sided binomial McNemar test",
        "conclusion": (
            "statistically significant at alpha=0.05"
            if p_value < 0.05
            else "not statistically significant at alpha=0.05"
        ),
    }
