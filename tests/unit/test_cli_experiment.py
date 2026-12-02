"""Tests that M15 CLI commands invoke the paired experiment runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import rag_benchmark.cli as cli
from rag_benchmark.config import AppConfig
from rag_benchmark.schemas import ExperimentSummary


def _summary() -> ExperimentSummary:
    return ExperimentSummary(
        experiment_id="test-run",
        timestamp="2026-01-01T00:00:00Z",
        dataset_name="hotpotqa",
        split="dev",
        sample_size=5,
        sample_seed=19,
        model_id="openai/gpt-oss-120b",
        embedding_model_id="sentence-transformers/all-MiniLM-L6-v2",
        sample_example_ids=[f"e{i}" for i in range(5)],
        standard_metrics_summary={},
        agentic_metrics_summary={},
        paired_comparison_summary={"wins": 1, "ties": 3, "regressions": 1},
        artifacts={"run_directory": "results/test-run"},
    )


@pytest.mark.unit
def test_run_paired_cli_applies_sample_overrides_and_calls_runner(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = AppConfig()
    captured: dict[str, Any] = {}
    monkeypatch.setattr(cli, "load_config", lambda _path: config)

    def fake_run_experiment(
        actual_config: AppConfig,
        *,
        systems: list[str],
    ) -> ExperimentSummary:
        captured["config"] = actual_config
        captured["systems"] = systems
        return _summary()

    from rag_benchmark.experiments import runner

    monkeypatch.setattr(runner, "run_experiment", fake_run_experiment)
    exit_code = cli.main(
        [
            "--config",
            "unused.yaml",
            "run-paired",
            "--dataset",
            "hotpotqa",
            "--split",
            "dev",
            "--limit",
            "5",
            "--seed",
            "19",
        ]
    )

    assert exit_code == 0
    assert captured["systems"] == ["standard", "agentic"]
    assert captured["config"].dataset.sample_limit == 5
    assert captured["config"].dataset.sample_seed == 19
    assert captured["config"].experiment.sample_size == 5
    assert captured["config"].experiment.seed == 19
    assert "1 wins, 3 ties, 1 regressions" in capsys.readouterr().out


@pytest.mark.unit
def test_run_cli_failure_redacts_api_key(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = AppConfig()
    config.llm.api_key = "private-cli-key"
    monkeypatch.setattr(cli, "load_config", lambda _path: config)

    from rag_benchmark.experiments import runner

    def fail_run(*_args: Any, **_kwargs: Any) -> ExperimentSummary:
        raise RuntimeError("request failed with private-cli-key")

    monkeypatch.setattr(runner, "run_experiment", fail_run)
    exit_code = cli.main(["run", "--system", "standard"])

    output = capsys.readouterr().err
    assert exit_code == 1
    assert "private-cli-key" not in output
    assert "[REDACTED]" in output


@pytest.mark.unit
def test_evaluate_cli_resolves_saved_run_and_reports_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from rag_benchmark.evaluation import report

    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        report,
        "find_experiment_directory",
        lambda path, **kwargs: captured.update(path=path, **kwargs) or Path("results/run-a"),
    )
    monkeypatch.setattr(
        report,
        "evaluate_saved_experiment",
        lambda path: {
            "experiment_id": "run-a",
            "report": "results/run-a/report.md",
            "plots": {
                "quality": "results/run-a/answer_quality.png",
                "efficiency": "results/run-a/efficiency.png",
            },
            "error_count": 0,
        },
    )

    exit_code = cli.main(
        [
            "evaluate",
            "--results-dir",
            "results",
            "--dataset",
            "hotpotqa",
            "--split",
            "dev",
            "--experiment-id",
            "run-a",
        ]
    )

    assert exit_code == 0
    assert captured == {
        "path": "results",
        "dataset_name": "hotpotqa",
        "split": "dev",
        "experiment_id": "run-a",
    }
    output = capsys.readouterr().out
    assert "Evaluation complete: run-a" in output
    assert "report.md" in output
