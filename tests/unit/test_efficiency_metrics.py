"""Tests for RAG run efficiency aggregation."""

from __future__ import annotations

import pytest

from rag_benchmark.evaluation.efficiency_metrics import calculate_efficiency_metrics
from rag_benchmark.schemas import RAGRunResult


def _run(example_id: str, metrics: dict[str, object]) -> RAGRunResult:
    return RAGRunResult(
        example_id=example_id,
        system_name="standard",
        answer="answer",
        metrics=metrics,
    )


@pytest.mark.unit
def test_calculate_efficiency_metrics_sums_means_and_missing_measurements() -> None:
    results = [
        _run(
            "e1",
            {
                "retrieval_calls": 1,
                "llm_calls": 1,
                "unique_passages_retrieved": 3,
                "latency_ms": 100.0,
                "prompt_tokens": 10,
                "completion_tokens": 5,
            },
        ),
        _run(
            "e2",
            {
                "retrieval_calls": 2,
                "llm_calls": 4,
                "unique_passages_retrieved": 6,
                "latency_ms": 200.0,
                "total_tokens": 30,
            },
        ),
    ]

    metrics = calculate_efficiency_metrics(results)

    assert metrics["run_count"] == 2
    assert metrics["retrieval_calls_total"] == 3.0
    assert metrics["retrieval_calls_mean"] == 1.5
    assert metrics["llm_calls_total"] == 5.0
    assert metrics["unique_passages_retrieved_total"] == 9.0
    assert metrics["latency_ms_mean"] == 150.0
    assert metrics["prompt_tokens_total"] == 10.0
    assert metrics["completion_tokens_total"] == 5.0
    assert metrics["total_tokens_total"] == 45.0
    assert metrics["latency_ms_measured_runs"] == 2
    assert metrics["prompt_tokens_missing_runs"] == 1


@pytest.mark.unit
def test_calculate_efficiency_metrics_does_not_invent_missing_values() -> None:
    metrics = calculate_efficiency_metrics([_run("e1", {})])

    assert metrics["latency_ms_total"] is None
    assert metrics["latency_ms_mean"] is None
    assert metrics["latency_ms_missing_runs"] == 1
    assert metrics["retrieval_calls_total"] == 0.0
    assert metrics["retrieval_calls_missing_runs"] == 1


@pytest.mark.unit
def test_calculate_efficiency_metrics_rejects_invalid_numeric_metrics() -> None:
    with pytest.raises(ValueError, match="must be numeric"):
        calculate_efficiency_metrics([_run("e1", {"latency_ms": "quick"})])

    with pytest.raises(ValueError, match="non-negative"):
        calculate_efficiency_metrics([_run("e1", {"llm_calls": -1})])
