"""Tests for the independent RAGAS paired-output exporter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prepare_ragas_datasets import (
    build_ragas_datasets,
    load_paired_examples,
    write_ragas_datasets,
)


def _paired_example() -> dict[str, object]:
    return {
        "user_input": "What is the refund window?",
        "reference": "Refunds are allowed within 30 days.",
        "standard": {
            "retrieved_contexts": ["Refunds are allowed within 30 days."],
            "response": "30 days.",
        },
        "agentic": {
            "retrieved_contexts": ["Refunds are allowed within 30 days.", "Policy."],
            "response": "Customers have 30 days.",
        },
    }


@pytest.mark.unit
def test_build_ragas_datasets_emits_expected_per_system_schema() -> None:
    datasets = build_ragas_datasets([_paired_example()])

    assert datasets["standard"] == [
        {
            "user_input": "What is the refund window?",
            "retrieved_contexts": ["Refunds are allowed within 30 days."],
            "response": "30 days.",
            "reference": "Refunds are allowed within 30 days.",
        }
    ]
    assert datasets["agentic"][0]["retrieved_contexts"] == [
        "Refunds are allowed within 30 days.",
        "Policy.",
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("example", "message"),
    [
        ({}, "user_input"),
        (
            {
                **_paired_example(),
                "agentic": {
                    "retrieved_contexts": ["Context."],
                    "response": "",
                },
            },
            "response",
        ),
        (
            {
                **_paired_example(),
                "standard": {
                    "retrieved_contexts": "not a list",
                    "response": "Answer.",
                },
            },
            "retrieved_contexts",
        ),
    ],
)
def test_build_ragas_datasets_rejects_malformed_pairs(
    example: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_ragas_datasets([example])


@pytest.mark.unit
def test_build_ragas_datasets_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="non-empty JSON array"):
        build_ragas_datasets([])


@pytest.mark.unit
def test_write_and_load_ragas_datasets_round_trip(tmp_path: Path) -> None:
    datasets = build_ragas_datasets([_paired_example()])
    output_paths = write_ragas_datasets(datasets, tmp_path / "out")

    assert set(output_paths) == {"standard", "agentic"}
    assert json.loads(output_paths["standard"].read_text(encoding="utf-8")) == (
        datasets["standard"]
    )
    assert load_paired_examples(output_paths["standard"]) == datasets["standard"]


@pytest.mark.unit
def test_load_paired_examples_reports_invalid_json(tmp_path: Path) -> None:
    source = tmp_path / "invalid.json"
    source.write_text("{", encoding="utf-8")

    with pytest.raises(ValueError, match="not valid JSON"):
        load_paired_examples(source)
