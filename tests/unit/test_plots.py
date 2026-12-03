"""Headless plotting tests using values from representative saved summaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_benchmark.evaluation.plots import (
    generate_answer_quality_plot,
    generate_efficiency_plot,
    generate_per_question_outcomes_plot,
)


@pytest.mark.unit
def test_plots_write_pngs_from_persisted_value_shapes(tmp_path: Path) -> None:
    summary = {
        "systems": [
            {
                "system": "standard",
                "exact_match": "0.5",
                "f1": "0.6",
                "latency_ms_mean": "100",
                "retrieval_calls_mean": "1",
                "llm_calls_mean": "1",
                "total_tokens_mean": "200",
            },
            {
                "system": "agentic",
                "exact_match": "0.6",
                "f1": "0.7",
                "latency_ms_mean": "250",
                "retrieval_calls_mean": "3",
                "llm_calls_mean": "6",
                "total_tokens_mean": "900",
            },
        ]
    }

    answer_path = tmp_path / "nested" / "answer_quality.png"
    efficiency_path = tmp_path / "nested" / "efficiency.png"
    outcomes_path = tmp_path / "nested" / "per_question_outcomes.png"
    generate_answer_quality_plot(summary, answer_path)
    generate_efficiency_plot(summary, efficiency_path)
    generate_per_question_outcomes_plot(
        [{"outcome": "win"}, {"outcome": "tie"}, {"outcome": "regression"}],
        outcomes_path,
    )

    for path in (answer_path, efficiency_path, outcomes_path):
        assert path.is_file()
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert path.stat().st_size > 1000


@pytest.mark.unit
def test_plots_report_missing_data_and_invalid_outcomes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no usable answer-quality"):
        generate_answer_quality_plot({"systems": [{"system": "standard"}]}, tmp_path / "a.png")
    with pytest.raises(ValueError, match="no usable efficiency"):
        generate_efficiency_plot({"systems": [{"system": "standard"}]}, tmp_path / "e.png")
    with pytest.raises(ValueError, match="Unknown paired outcome"):
        generate_per_question_outcomes_plot(
            [{"outcome": "unknown"}],
            tmp_path / "o.png",
        )
    with pytest.raises(ValueError, match="cannot be empty"):
        generate_per_question_outcomes_plot([], tmp_path / "empty.png")
