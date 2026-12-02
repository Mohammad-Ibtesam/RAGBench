"""Paired answer-quality and operational-cost comparison (Milestone 14)."""

from __future__ import annotations

from typing import Any

from rag_benchmark.evaluation.answer_metrics import exact_match_score, f1_score
from rag_benchmark.evaluation.retrieval_metrics import supporting_fact_metrics
from rag_benchmark.evaluation.statistics import mcnemar_test, paired_bootstrap_ci
from rag_benchmark.schemas import (
    BenchmarkExample,
    PairedComparisonResult,
    RAGRunResult,
)


def _validate_unique_ids(results: list[RAGRunResult], label: str) -> set[str]:
    ids = [result.example_id for result in results]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate example_id detected in {label} results.")
    return set(ids)


def _score_answer(answer: str, gold_answers: list[str]) -> tuple[float, float]:
    if not gold_answers or any(not isinstance(gold, str) for gold in gold_answers):
        raise ValueError("Every benchmark example must contain at least one gold answer.")
    em = max(exact_match_score(answer, gold) for gold in gold_answers)
    f1 = max(f1_score(answer, gold)[0] for gold in gold_answers)
    return em, f1


def extract_retrieved_passage_ids(result: RAGRunResult) -> list[str]:
    """Extract all retrieved IDs from known trace structures, falling back to sources."""
    passage_ids: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            passage = value.get("passage")
            if isinstance(passage, dict):
                passage_id = passage.get("passage_id")
                if isinstance(passage_id, str):
                    passage_ids.add(passage_id)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(result.trace)
    return sorted(passage_ids) if passage_ids else result.source_passage_ids


def compare_paired_runs(
    standard_results: list[RAGRunResult],
    agentic_results: list[RAGRunResult],
    examples: list[BenchmarkExample],
    *,
    num_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Align results strictly by ID and compare both systems against gold data.

    Per-example outcomes are based on token F1: positive Agentic-minus-Standard
    delta is a win, negative is a regression, and equality is a tie. Gold scores
    are the best score against any accepted HotpotQA answer.

    Args:
        standard_results: Standard RAG run outputs.
        agentic_results: Agentic RAG run outputs.
        examples: Benchmark examples containing gold annotations.

    Returns:
        Dictionary containing paired records and aggregate quality/cost summary.

    Raises:
        ValueError: If example sets do not align or duplicates exist.
    """
    standard_ids = _validate_unique_ids(standard_results, "Standard RAG")
    agentic_ids = _validate_unique_ids(agentic_results, "Agentic RAG")
    example_ids = [example.example_id for example in examples]
    if len(example_ids) != len(set(example_ids)):
        raise ValueError("Duplicate example_id detected in benchmark examples.")
    expected_ids = set(example_ids)
    if standard_ids != agentic_ids or standard_ids != expected_ids:
        missing_or_extra = {
            "standard_vs_agentic": sorted(standard_ids ^ agentic_ids),
            "runs_vs_examples": sorted(standard_ids ^ expected_ids),
        }
        raise ValueError(f"Paired example IDs do not align: {missing_or_extra}.")

    standard_by_id = {result.example_id: result for result in standard_results}
    agentic_by_id = {result.example_id: result for result in agentic_results}
    examples_by_id = {example.example_id: example for example in examples}
    records: list[PairedComparisonResult] = []
    standard_support: dict[str, list[float]] = {
        "precision": [],
        "recall": [],
        "f1": [],
    }
    agentic_support: dict[str, list[float]] = {
        "precision": [],
        "recall": [],
        "f1": [],
    }

    for example_id in sorted(expected_ids):
        standard = standard_by_id[example_id]
        agentic = agentic_by_id[example_id]
        example = examples_by_id[example_id]
        if standard.system_name != "standard":
            raise ValueError(
                f"Run {example_id!r} in standard_results has system_name "
                f"{standard.system_name!r}."
            )
        if agentic.system_name != "agentic":
            raise ValueError(
                f"Run {example_id!r} in agentic_results has system_name "
                f"{agentic.system_name!r}."
            )

        standard_em, standard_f1 = _score_answer(standard.answer, example.gold_answers)
        agentic_em, agentic_f1 = _score_answer(agentic.answer, example.gold_answers)
        standard_sf = supporting_fact_metrics(
            extract_retrieved_passage_ids(standard),
            example.supporting_facts,
            {passage.passage_id: passage for passage in example.passages},
        )
        agentic_sf = supporting_fact_metrics(
            extract_retrieved_passage_ids(agentic),
            example.supporting_facts,
            {passage.passage_id: passage for passage in example.passages},
        )
        for metric in ("precision", "recall", "f1"):
            standard_support[metric].append(standard_sf[f"supporting_fact_{metric}"])
            agentic_support[metric].append(agentic_sf[f"supporting_fact_{metric}"])

        f1_delta = agentic_f1 - standard_f1
        outcome = "win" if f1_delta > 0 else "regression" if f1_delta < 0 else "tie"
        records.append(
            PairedComparisonResult(
                example_id=example_id,
                standard_em=standard_em,
                agentic_em=agentic_em,
                standard_f1=standard_f1,
                agentic_f1=agentic_f1,
                em_delta=agentic_em - standard_em,
                f1_delta=f1_delta,
                outcome=outcome,
                standard_retrieval_calls=int(standard.metrics.get("retrieval_calls", 0)),
                agentic_retrieval_calls=int(agentic.metrics.get("retrieval_calls", 0)),
                standard_llm_calls=int(standard.metrics.get("llm_calls", 0)),
                agentic_llm_calls=int(agentic.metrics.get("llm_calls", 0)),
                standard_total_tokens=standard.metrics.get("total_tokens"),
                agentic_total_tokens=agentic.metrics.get("total_tokens"),
                standard_latency_ms=standard.metrics.get("latency_ms"),
                agentic_latency_ms=agentic.metrics.get("latency_ms"),
            )
        )

    count = len(records)
    summary: dict[str, Any] = {
        "example_count": count,
        "standard_em_mean": sum(record.standard_em for record in records) / count
        if count
        else 0.0,
        "agentic_em_mean": sum(record.agentic_em for record in records) / count
        if count
        else 0.0,
        "em_delta_mean": sum(record.em_delta for record in records) / count
        if count
        else 0.0,
        "standard_f1_mean": sum(record.standard_f1 for record in records) / count
        if count
        else 0.0,
        "agentic_f1_mean": sum(record.agentic_f1 for record in records) / count
        if count
        else 0.0,
        "f1_delta_mean": sum(record.f1_delta for record in records) / count
        if count
        else 0.0,
        "wins": sum(record.outcome == "win" for record in records),
        "ties": sum(record.outcome == "tie" for record in records),
        "regressions": sum(record.outcome == "regression" for record in records),
        **{
            f"{system}_supporting_fact_{metric}_mean": sum(values) / count
            if count
            else 0.0
            for system, support_metrics in (
                ("standard", standard_support),
                ("agentic", agentic_support),
            )
            for metric, values in support_metrics.items()
        },
    }
    statistical_tests = {
        "exact_match_bootstrap": paired_bootstrap_ci(
            [record.standard_em for record in records],
            [record.agentic_em for record in records],
            num_bootstrap=num_bootstrap,
            seed=seed,
        ),
        "f1_bootstrap": paired_bootstrap_ci(
            [record.standard_f1 for record in records],
            [record.agentic_f1 for record in records],
            num_bootstrap=num_bootstrap,
            seed=seed,
        ),
        "exact_match_mcnemar": mcnemar_test(
            [record.standard_em == 1.0 for record in records],
            [record.agentic_em == 1.0 for record in records],
        ),
    }
    return {
        "paired_records": records,
        "summary": summary,
        "statistical_tests": statistical_tests,
    }
