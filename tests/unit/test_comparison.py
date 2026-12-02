"""Tests for strict paired answer evaluation."""

from __future__ import annotations

from dataclasses import replace

import pytest

from rag_benchmark.evaluation.comparison import compare_paired_runs
from rag_benchmark.schemas import BenchmarkExample, RAGRunResult
from tests.fixtures.synthetic_examples import create_synthetic_benchmark_example


def _run(
    example_id: str,
    system_name: str,
    answer: str,
    source_passage_ids: list[str] | None = None,
) -> RAGRunResult:
    return RAGRunResult(
        example_id=example_id,
        system_name=system_name,  # type: ignore[arg-type]
        answer=answer,
        source_passage_ids=source_passage_ids or [],
        metrics={"retrieval_calls": 1, "llm_calls": 1, "total_tokens": 12},
    )


@pytest.mark.unit
def test_compare_paired_runs_scores_best_gold_and_reports_outcomes() -> None:
    first = create_synthetic_benchmark_example(example_id="e1", answer="yes")
    second = create_synthetic_benchmark_example(example_id="e2", answer="no")
    examples = [first, second]

    result = compare_paired_runs(
        standard_results=[
            _run("e1", "standard", "yes", [first.passages[0].passage_id]),
            _run("e2", "standard", "yes"),
        ],
        agentic_results=[
            _run(
                "e1",
                "agentic",
                "yes",
                [first.passages[0].passage_id, first.passages[1].passage_id],
            ),
            _run("e2", "agentic", "no"),
        ],
        examples=examples,
    )

    records = result["paired_records"]
    assert [record.example_id for record in records] == ["e1", "e2"]
    assert [record.outcome for record in records] == ["tie", "win"]
    assert records[0].standard_em == records[0].agentic_em == 1.0
    assert records[1].agentic_f1 == 1.0
    assert records[0].standard_retrieval_calls == 1
    assert result["summary"]["wins"] == 1
    assert result["summary"]["ties"] == 1
    assert result["summary"]["regressions"] == 0
    assert result["summary"]["standard_supporting_fact_recall_mean"] == 0.25
    assert result["summary"]["agentic_supporting_fact_recall_mean"] == 0.5
    assert result["summary"]["agentic_supporting_fact_precision_mean"] == 0.5
    assert result["statistical_tests"]["exact_match_mcnemar"]["discordant_pairs"] == 1
    assert "f1_bootstrap" in result["statistical_tests"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("standard", "agentic", "examples", "message"),
    [
        (
            [_run("e1", "standard", "yes"), _run("e1", "standard", "yes")],
            [_run("e1", "agentic", "yes")],
            [create_synthetic_benchmark_example("e1")],
            "Duplicate example_id.*Standard",
        ),
        (
            [_run("e1", "standard", "yes")],
            [_run("e2", "agentic", "yes")],
            [
                create_synthetic_benchmark_example("e1"),
                create_synthetic_benchmark_example("e2"),
            ],
            "do not align",
        ),
        (
            [_run("e1", "agentic", "yes")],
            [_run("e1", "agentic", "yes")],
            [create_synthetic_benchmark_example("e1")],
            "standard_results has system_name",
        ),
        (
            [_run("e1", "standard", "yes")],
            [_run("e1", "agentic", "yes")],
            [
                create_synthetic_benchmark_example("e1"),
                create_synthetic_benchmark_example("e1"),
            ],
            "Duplicate example_id.*benchmark examples",
        ),
    ],
)
def test_compare_paired_runs_rejects_invalid_alignment(
    standard: list[RAGRunResult],
    agentic: list[RAGRunResult],
    examples: list[BenchmarkExample],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        compare_paired_runs(standard, agentic, examples)


@pytest.mark.unit
def test_compare_paired_runs_requires_gold_answers() -> None:
    example = create_synthetic_benchmark_example("e1")
    example_without_gold = BenchmarkExample(
        example_id=example.example_id,
        question=example.question,
        passages=example.passages,
    )

    with pytest.raises(ValueError, match="at least one gold answer"):
        compare_paired_runs(
            [_run("e1", "standard", "yes")],
            [_run("e1", "agentic", "yes")],
            [example_without_gold],
        )


@pytest.mark.unit
def test_compare_paired_runs_scores_all_retrieved_not_only_cited_passages() -> None:
    example = create_synthetic_benchmark_example("e1")
    standard = replace(
        _run("e1", "standard", "yes", [example.passages[0].passage_id]),
        trace={
            "retrieval": {
                "results": [
                    {"passage": example.passages[0].to_dict()},
                    {"passage": example.passages[1].to_dict()},
                ]
            }
        },
    )

    result = compare_paired_runs(
        [standard],
        [_run("e1", "agentic", "yes")],
        [example],
    )

    assert result["summary"]["standard_supporting_fact_recall_mean"] == 1.0
    assert result["summary"]["standard_supporting_fact_precision_mean"] == 1.0
