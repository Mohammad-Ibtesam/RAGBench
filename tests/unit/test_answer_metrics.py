"""Unit tests for HotpotQA answer normalization and evaluation metrics."""

from __future__ import annotations

import pytest

from rag_benchmark.evaluation.answer_metrics import (
    exact_match_score,
    f1_score,
    normalize_answer,
)


@pytest.mark.unit
def test_normalize_answer() -> None:
    assert normalize_answer("The United States of America.") == "united states of america"
    assert normalize_answer("  An Apple, a day! ") == "apple day"
    assert normalize_answer("Scott Derrickson") == "scott derrickson"


@pytest.mark.unit
def test_exact_match_score() -> None:
    assert exact_match_score("Scott Derrickson", "scott derrickson") == 1.0
    assert exact_match_score("The Director", "director") == 1.0
    assert exact_match_score("yes", "no") == 0.0


@pytest.mark.unit
def test_f1_score() -> None:
    # Exact match -> F1 = 1.0
    f1, p, r = f1_score("Prime Minister of India", "Prime Minister of India")
    assert f1 == 1.0
    assert p == 1.0
    assert r == 1.0

    # Partial match
    # prediction: "Prime Minister" (2 tokens: prime, minister)
    # gold: "Prime Minister of India" (3 tokens: prime, minister, india - 'of' might stay or go, here 'of' remains, 'prime minister of india' -> 4 tokens)
    f1, p, r = f1_score("Prime Minister", "Prime Minister of India")
    assert 0.0 < f1 < 1.0
    assert p == 1.0  # all predicted tokens are in gold
    assert r < 1.0  # not all gold tokens are in prediction

    # Zero overlap
    f1, p, r = f1_score("Albert Einstein", "Marie Curie")
    assert f1 == 0.0
    assert p == 0.0
    assert r == 0.0
