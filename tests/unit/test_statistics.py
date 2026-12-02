"""Tests for paired bootstrap and exact McNemar analysis."""

from __future__ import annotations

import pytest

from rag_benchmark.evaluation.statistics import mcnemar_test, paired_bootstrap_ci


@pytest.mark.unit
def test_paired_bootstrap_ci_is_reproducible_and_resamples_pairs() -> None:
    standard = [0.0, 1.0]
    agentic = [1.0, 1.0]

    result = paired_bootstrap_ci(
        standard,
        agentic,
        num_bootstrap=1000,
        seed=17,
    )
    repeated = paired_bootstrap_ci(
        standard,
        agentic,
        num_bootstrap=1000,
        seed=17,
    )

    assert result == repeated
    assert result["mean_delta"] == 0.5
    assert result["ci_lower"] == 0.0
    assert result["ci_upper"] == 1.0
    assert 0.0 < result["p_value"] <= 1.0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("standard", "agentic", "options", "message"),
    [
        ([1.0], [], {}, "Mismatched paired scores"),
        ([], [], {}, "cannot be empty"),
        ([float("nan")], [0.0], {}, "finite numeric"),
        ([0.0], [1.0], {"num_bootstrap": 0}, "positive integer"),
        ([0.0], [1.0], {"confidence_level": 1.0}, "strictly between"),
        ([0.0], [1.0], {"seed": True}, "seed must be an integer"),
    ],
)
def test_paired_bootstrap_ci_rejects_invalid_inputs(
    standard: list[float],
    agentic: list[float],
    options: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        paired_bootstrap_ci(standard, agentic, **options)  # type: ignore[arg-type]


@pytest.mark.unit
def test_mcnemar_test_matches_known_contingency_table() -> None:
    result = mcnemar_test(
        [True, True, False, False, True],
        [True, False, True, False, True],
    )

    assert result["contingency_table"] == [[2, 1], [1, 1]]
    assert result["standard_only_correct"] == 1
    assert result["agentic_only_correct"] == 1
    assert result["discordant_pairs"] == 2
    assert result["chi2_statistic"] == 0.0
    assert result["p_value"] == 1.0


@pytest.mark.unit
def test_mcnemar_exact_binomial_probability_for_four_discordant_pairs() -> None:
    result = mcnemar_test(
        [True, True, True, True, False],
        [False, False, False, False, False],
    )

    assert result["contingency_table"] == [[0, 4], [0, 1]]
    assert result["p_value"] == 0.125
    assert result["conclusion"] == "not statistically significant at alpha=0.05"


@pytest.mark.unit
def test_mcnemar_rejects_mismatched_empty_and_non_boolean_inputs() -> None:
    with pytest.raises(ValueError, match="identical lengths"):
        mcnemar_test([True], [])
    with pytest.raises(ValueError, match="cannot be empty"):
        mcnemar_test([], [])
    with pytest.raises(ValueError, match="only bool"):
        mcnemar_test([1], [True])  # type: ignore[list-item]
