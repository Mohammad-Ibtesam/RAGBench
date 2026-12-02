"""Offline tests for paired experiment execution and reproducibility."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from rag_benchmark.config import AppConfig
from rag_benchmark.experiments.runner import run_experiment
from rag_benchmark.experiments.result_store import read_jsonl
from rag_benchmark.schemas import BenchmarkExample, QuestionInput, RAGRunResult
from tests.fixtures.synthetic_examples import create_synthetic_benchmark_example


class _Pipeline:
    def __init__(
        self,
        system_name: str,
        *,
        answer: str,
        fail_example: str | None = None,
    ) -> None:
        self.system_name = system_name
        self.answer = answer
        self.fail_example = fail_example
        self.calls: list[str] = []

    def run(self, question_input: QuestionInput) -> RAGRunResult:
        assert not hasattr(question_input, "gold_answers")
        self.calls.append(question_input.example_id)
        if question_input.example_id == self.fail_example:
            raise RuntimeError("controlled pipeline failure")
        retrieved = question_input.passages[:2]
        return RAGRunResult(
            example_id=question_input.example_id,
            system_name=self.system_name,  # type: ignore[arg-type]
            answer=self.answer,
            source_passage_ids=[passage.passage_id for passage in retrieved],
            trace={
                "retrieval": {
                    "results": [
                        {"passage": passage.to_dict()} for passage in retrieved
                    ]
                }
            },
            metrics={
                "retrieval_calls": 1 if self.system_name == "standard" else 2,
                "llm_calls": 1 if self.system_name == "standard" else 3,
                "unique_passages_retrieved": len(retrieved),
                "latency_ms": 10.0,
                "prompt_tokens": 20,
                "completion_tokens": 5,
                "total_tokens": 25,
            },
        )


def _examples(count: int = 5) -> list[BenchmarkExample]:
    return [
        create_synthetic_benchmark_example(example_id=f"example_{index}")
        for index in range(count)
    ]


def _config(results_dir: Path, limit: int = 3) -> AppConfig:
    config = AppConfig()
    config.experiment.results_dir = str(results_dir)
    config.dataset.sample_limit = limit
    config.dataset.sample_seed = 13
    config.llm.api_key = "private-test-key"
    return config


@pytest.mark.unit
def test_run_experiment_writes_paired_reproducible_artifacts(tmp_path: Path) -> None:
    config = _config(tmp_path / "results")
    standard = _Pipeline("standard", answer="yes")
    agentic = _Pipeline("agentic", answer="yes")

    summary = run_experiment(
        config,
        systems=["standard", "agentic"],
        examples=_examples(),
        pipeline_overrides={"standard": standard, "agentic": agentic},
    )

    run_directory = Path(summary.artifacts["run_directory"])
    records = read_jsonl(summary.artifacts["per_example_results"])
    manifest = json.loads(Path(summary.artifacts["manifest"]).read_text())
    with Path(summary.artifacts["summary"]).open(encoding="utf-8", newline="") as file:
        summary_rows = list(csv.DictReader(file))
    with Path(summary.artifacts["paired_comparison"]).open(
        encoding="utf-8", newline=""
    ) as file:
        paired_rows = list(csv.DictReader(file))

    assert len(summary.sample_example_ids) == 3
    assert standard.calls == agentic.calls == summary.sample_example_ids
    assert summary.sample_seed == 13
    assert summary.model_id == "openai/gpt-oss-120b"
    assert len(records) == 6
    assert len({(record["example_id"], record["system_name"]) for record in records}) == 6
    assert all(record["passage_pool_fingerprint"] for record in records)
    assert all(record["provider"] == "groq" for record in records)
    assert all("private-test-key" not in json.dumps(record) for record in records)
    assert "private-test-key" not in json.dumps(manifest)
    assert manifest["status"] == "complete"
    assert manifest["sample"]["example_ids"] == summary.sample_example_ids
    assert manifest["passage_pool_fingerprint"]
    assert set(manifest["prompt_versions"]) == {"standard", "agentic"}
    assert len(summary_rows) == 2
    assert {row["system"] for row in summary_rows} == {"standard", "agentic"}
    assert len(paired_rows) == 3
    assert summary.paired_comparison_summary["wins"] == 0
    assert summary.paired_comparison_summary["ties"] == 3
    assert (run_directory / "manifest.json").is_file()


@pytest.mark.unit
def test_run_experiment_single_system_and_partial_failures_are_persisted(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path / "results", limit=2)
    standard = _Pipeline(
        "standard",
        answer="yes",
        fail_example="example_0",
    )

    summary = run_experiment(
        config,
        systems=["standard"],
        examples=_examples(2),
        pipeline_overrides={"standard": standard},
    )

    records = read_jsonl(summary.artifacts["per_example_results"])
    assert len(records) == 2
    assert sum(record["error"] is not None for record in records) == 1
    assert summary.paired_comparison_summary == {}
    manifest = json.loads(Path(summary.artifacts["manifest"]).read_text())
    assert manifest["error_count"] == 1
    assert "paired_comparison" not in summary.artifacts


@pytest.mark.unit
def test_run_experiment_rejects_duplicate_ids_and_undersized_sample(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path / "results", limit=2)
    pipeline = _Pipeline("standard", answer="yes")

    with pytest.raises(ValueError, match="duplicate example IDs"):
        run_experiment(
            config,
            systems=["standard"],
            examples=[_examples(1)[0], _examples(1)[0]],
            pipeline_overrides={"standard": pipeline},
        )

    with pytest.raises(ValueError, match="only 1 examples are available"):
        run_experiment(
            config,
            systems=["standard"],
            examples=_examples(1),
            pipeline_overrides={"standard": pipeline},
        )


@pytest.mark.unit
def test_run_experiment_repeats_sample_ids_without_overwriting_runs(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path / "results", limit=3)
    examples = _examples(5)

    first = run_experiment(
        config,
        systems=["standard"],
        examples=examples,
        pipeline_overrides={"standard": _Pipeline("standard", answer="yes")},
    )
    second = run_experiment(
        config,
        systems=["standard"],
        examples=examples,
        pipeline_overrides={"standard": _Pipeline("standard", answer="yes")},
    )

    assert first.sample_example_ids == second.sample_example_ids
    assert first.artifacts["run_directory"] != second.artifacts["run_directory"]
    assert Path(first.artifacts["per_example_results"]).is_file()
    assert Path(second.artifacts["per_example_results"]).is_file()


@pytest.mark.unit
def test_run_experiment_rejects_invalid_systems_and_duplicates(tmp_path: Path) -> None:
    config = _config(tmp_path / "results", limit=1)
    example = _examples(1)

    with pytest.raises(ValueError, match="Duplicate system names"):
        run_experiment(config, systems=["standard", "standard"], examples=example)

    with pytest.raises(ValueError, match="Unsupported system names"):
        run_experiment(config, systems=["unknown"], examples=example)


@pytest.mark.unit
def test_run_experiment_records_pipeline_exceptions_and_continues(tmp_path: Path) -> None:
    config = _config(tmp_path / "results", limit=2)
    standard = _Pipeline("standard", answer="yes", fail_example="example_0")
    agentic = _Pipeline("agentic", answer="yes")

    summary = run_experiment(
        config,
        examples=_examples(2),
        pipeline_overrides={"standard": standard, "agentic": agentic},
    )

    records = read_jsonl(summary.artifacts["per_example_results"])
    failed_standard = next(
        record
        for record in records
        if record["system_name"] == "standard" and record["error"] is not None
    )
    assert failed_standard["error"] == "controlled pipeline failure"
    assert len(records) == 4
    assert json.loads(Path(summary.artifacts["manifest"]).read_text())["error_count"] == 1


@pytest.mark.unit
def test_run_experiment_rejects_bad_pipeline_result(tmp_path: Path) -> None:
    class BadPipeline:
        def run(self, question_input: QuestionInput) -> Any:
            return {"answer": "not a RAGRunResult"}

    config = _config(tmp_path / "results", limit=1)
    with pytest.raises(TypeError, match="must return RAGRunResult"):
        run_experiment(
            config,
            systems=["standard"],
            examples=_examples(1),
            pipeline_overrides={"standard": BadPipeline()},  # type: ignore[dict-item]
        )
