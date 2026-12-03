"""Tests for saved-run analysis and report generation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from rag_benchmark.evaluation.report import (
    evaluate_saved_experiment,
    find_experiment_directory,
)
from rag_benchmark.experiments.result_store import write_csv, write_jsonl


def _saved_experiment(directory: Path) -> None:
    directory.mkdir(parents=True)
    sample_ids = ["e1", "e2"]
    manifest = {
        "experiment_id": "test-experiment",
        "timestamp": "2026-01-01T00:00:00Z",
        "status": "complete",
        "dataset": {"name": "hotpotqa", "split": "dev"},
        "sample": {"limit": 2, "seed": 42, "example_ids": sample_ids},
        "systems": ["standard", "agentic"],
        "provider": "groq",
        "model_id": "openai/gpt-oss-120b",
        "generation_parameters": {"temperature": 0.0},
        "embedding_model_id": "fake-embedding",
        "passage_pool_fingerprint": "pool-fingerprint",
        "config": {
            "retrieval": {"device": "cpu"},
            "standard_rag": {"top_k": 5},
            "agentic_rag": {"top_k": 5, "max_rounds": 3},
            "evaluation": {"bootstrap_iterations": 200, "bootstrap_seed": 13},
        },
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    raw_records = []
    for example_id in sample_ids:
        for system in ("standard", "agentic"):
            raw_records.append(
                {
                    "experiment_id": "test-experiment",
                    "system_name": system,
                    "example_id": example_id,
                    "answer": f"{system} answer",
                    "source_passage_ids": [f"{example_id}-p1"],
                    "trace": {
                        "query_history": [f"query for {example_id}"],
                        "retrieval": {
                            "results": [
                                {
                                    "passage": {
                                        "passage_id": f"{example_id}-p1",
                                    }
                                }
                            ]
                        },
                    },
                    "metrics": {},
                    "error": None,
                }
            )
    write_jsonl(directory / "per_example_results.jsonl", raw_records)

    write_csv(
        directory / "summary.csv",
        [
            {
                "system": "standard",
                "exact_match": 0.5,
                "f1": 0.5,
                "supporting_fact_precision": 0.4,
                "supporting_fact_recall": 0.5,
                "supporting_fact_f1": 0.44,
                "retrieval_calls_mean": 1.0,
                "llm_calls_mean": 1.0,
                "latency_ms_mean": 100.0,
                "total_tokens_mean": 20.0,
                "total_tokens_missing_runs": 0,
            },
            {
                "system": "agentic",
                "exact_match": 0.5,
                "f1": 0.5,
                "supporting_fact_precision": 0.5,
                "supporting_fact_recall": 0.5,
                "supporting_fact_f1": 0.5,
                "retrieval_calls_mean": 2.0,
                "llm_calls_mean": 4.0,
                "latency_ms_mean": 250.0,
                "total_tokens_mean": 90.0,
                "total_tokens_missing_runs": 0,
            },
        ],
    )

    paired_fields = [
        "example_id",
        "standard_em",
        "agentic_em",
        "standard_f1",
        "agentic_f1",
        "em_delta",
        "f1_delta",
        "outcome",
        "standard_retrieval_calls",
        "agentic_retrieval_calls",
        "standard_llm_calls",
        "agentic_llm_calls",
        "standard_total_tokens",
        "agentic_total_tokens",
        "standard_latency_ms",
        "agentic_latency_ms",
    ]
    paired_rows = [
        {
            "example_id": "e1",
            "standard_em": 0,
            "agentic_em": 1,
            "standard_f1": 0,
            "agentic_f1": 1,
            "em_delta": 1,
            "f1_delta": 1,
            "outcome": "win",
            "standard_retrieval_calls": 1,
            "agentic_retrieval_calls": 2,
            "standard_llm_calls": 1,
            "agentic_llm_calls": 4,
            "standard_total_tokens": 10,
            "agentic_total_tokens": 20,
            "standard_latency_ms": 100,
            "agentic_latency_ms": 200,
        },
        {
            "example_id": "e2",
            "standard_em": 1,
            "agentic_em": 0,
            "standard_f1": 1,
            "agentic_f1": 0,
            "em_delta": -1,
            "f1_delta": -1,
            "outcome": "regression",
            "standard_retrieval_calls": 1,
            "agentic_retrieval_calls": 2,
            "standard_llm_calls": 1,
            "agentic_llm_calls": 4,
            "standard_total_tokens": 10,
            "agentic_total_tokens": 20,
            "standard_latency_ms": 100,
            "agentic_latency_ms": 200,
        },
    ]
    write_csv(directory / "paired_comparison.csv", paired_rows, paired_fields)


@pytest.mark.unit
def test_evaluate_saved_experiment_builds_report_and_all_required_figures(
    tmp_path: Path,
) -> None:
    run_directory = tmp_path / "results" / "test-experiment"
    _saved_experiment(run_directory)

    result = evaluate_saved_experiment(run_directory)

    assert result["experiment_id"] == "test-experiment"
    assert result["error_count"] == 0
    assert result["statistics"]["bootstrap_iterations"] == 200
    assert result["statistics"]["bootstrap_seed"] == 13
    assert result["statistics"]["exact_match_mcnemar"]["contingency_table"] == [
        [0, 1],
        [1, 0],
    ]
    assert result["statistics"]["exact_match_mcnemar"]["p_value"] == 1.0
    report = Path(result["report"]).read_text(encoding="utf-8")
    assert "provided-context/distractor" in report
    assert "2 wins" not in report
    assert "1 wins" in report
    assert "Representative traces" in report
    assert "Latency measured / missing" in report
    assert "Analysis was regenerated from persisted JSONL/CSV/manifest files" in report
    for path in result["plots"].values():
        assert Path(path).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (run_directory / "statistical_analysis.json").is_file()
    updated_manifest = json.loads(
        (run_directory / "manifest.json").read_text(encoding="utf-8")
    )
    assert "report" in updated_manifest["artifacts"]


@pytest.mark.unit
def test_evaluate_saved_experiment_rejects_missing_paired_result(tmp_path: Path) -> None:
    run_directory = tmp_path / "run"
    _saved_experiment(run_directory)
    with (run_directory / "paired_comparison.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))
    write_csv(
        run_directory / "paired_comparison.csv",
        rows[:1],
        list(rows[0]),
    )

    with pytest.raises(ValueError, match="IDs do not match the manifest sample"):
        evaluate_saved_experiment(run_directory)


@pytest.mark.unit
def test_find_experiment_directory_requires_explicit_id_when_ambiguous(
    tmp_path: Path,
) -> None:
    root = tmp_path / "results"
    first = root / "first"
    second = root / "second"
    for directory, experiment_id in ((first, "run-a"), (second, "run-b")):
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(
            json.dumps(
                {
                    "experiment_id": experiment_id,
                    "dataset": {"name": "hotpotqa", "split": "dev"},
                }
            ),
            encoding="utf-8",
        )

    with pytest.raises(ValueError, match="specify --experiment-id"):
        find_experiment_directory(root, dataset_name="hotpotqa", split="dev")

    assert (
        find_experiment_directory(
            root,
            dataset_name="hotpotqa",
            split="dev",
            experiment_id="run-b",
        )
        == second
    )
