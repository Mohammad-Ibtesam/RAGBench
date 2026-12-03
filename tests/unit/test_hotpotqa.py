"""Unit tests for HotpotQA ingestion (Milestone 1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_benchmark.ingestion.hotpotqa import load_hotpotqa, select_sample, to_question_input
from rag_benchmark.schemas import BenchmarkExample, Passage, SupportingFact
from tests.fixtures.synthetic_examples import create_synthetic_benchmark_example


@pytest.mark.unit
def test_load_tiny_fixture_preserves_articles_and_labels(tiny_fixture_path: Path) -> None:
    examples = load_hotpotqa(tiny_fixture_path, split="dev")

    assert len(examples) == 2
    first = examples[0]
    assert first.example_id == "5a7a4f995542990178904833"
    assert first.question.startswith("Were Scott Derrickson")
    assert first.dataset_name == "hotpotqa"
    assert first.gold_answers == ["yes"]
    assert first.question_type_gold == "comparison"
    assert first.metadata["split"] == "dev"
    assert first.metadata["level"] == "medium"
    assert [passage.title for passage in first.passages] == [
        "Scott Derrickson",
        "Ed Wood",
        "Distractor Article",
    ]
    assert first.passages[0].sentence_indices == [0, 1]
    assert first.passages[0].example_id == first.example_id
    assert "Scott Derrickson" in first.passages[0].text
    assert "American director" in first.passages[0].text
    assert first.supporting_facts == [
        SupportingFact(title="Scott Derrickson", sentence_idx=0),
        SupportingFact(title="Ed Wood", sentence_idx=0),
    ]
    assert first.supporting_document_ids == [
        first.passages[0].passage_id,
        first.passages[1].passage_id,
    ]
    assert "is_supporting" not in first.passages[2].metadata

    second = examples[1]
    assert second.gold_answers == ["Prime Minister of India"]
    assert second.question_type_gold == "bridge"
    assert len(second.passages) == 2
    assert second.supporting_facts[1].sentence_idx == 1


@pytest.mark.unit
def test_load_is_stable_across_repeated_reads(tiny_fixture_path: Path) -> None:
    first = load_hotpotqa(tiny_fixture_path)
    second = load_hotpotqa(tiny_fixture_path)

    assert [example.to_dict() for example in first] == [example.to_dict() for example in second]
    assert [p.passage_id for p in first[0].passages] == [
        "5a7a4f995542990178904833_scott_derrickson_0",
        "5a7a4f995542990178904833_ed_wood_1",
        "5a7a4f995542990178904833_distractor_article_2",
    ]


@pytest.mark.unit
def test_unicode_and_punctuation_are_preserved(tmp_path: Path) -> None:
    path = tmp_path / "unicode.json"
    path.write_text(
        json.dumps(
            [
                {
                    "_id": "uni-1",
                    "question": "Who wrote Café — Müller?",
                    "answer": "Pina Bausch",
                    "type": "bridge",
                    "supporting_facts": [["Café — Müller", 0]],
                    "context": [
                        [
                            "Café — Müller",
                            ["Pina Bausch created Café — Müller in 1978."],
                        ]
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    example = load_hotpotqa(path)[0]
    assert example.passages[0].title == "Café — Müller"
    assert "Café — Müller" in example.passages[0].text
    assert example.gold_answers == ["Pina Bausch"]


@pytest.mark.unit
def test_question_input_has_no_gold_labels(tiny_fixture_path: Path) -> None:
    example = load_hotpotqa(tiny_fixture_path)[0]
    question_input = to_question_input(example)

    payload = question_input.to_dict()
    assert set(payload) == {"example_id", "question", "passages"}
    assert "gold_answers" not in payload
    assert "supporting_facts" not in payload
    assert "supporting_document_ids" not in payload
    assert "question_type_gold" not in payload
    serialized = json.dumps(payload)
    assert "supporting_facts" not in serialized
    assert example.gold_answers[0] not in serialized
    assert question_input.passages[0].passage_id == example.passages[0].passage_id


@pytest.mark.unit
def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="not found"):
        load_hotpotqa(missing)


@pytest.mark.unit
def test_invalid_split_raises_value_error(tiny_fixture_path: Path) -> None:
    with pytest.raises(ValueError, match="split"):
        load_hotpotqa(tiny_fixture_path, split="test")


@pytest.mark.unit
@pytest.mark.parametrize(
    "payload, match",
    [
        ({"data": []}, "JSON array"),
        ([{"question": "Q?", "answer": "A", "context": [], "supporting_facts": []}], "_id"),
        (
            [
                {
                    "_id": "bad-context",
                    "question": "Q?",
                    "answer": "A",
                    "context": ["not-a-pair"],
                    "supporting_facts": [],
                }
            ],
            "context item",
        ),
        (
            [
                {
                    "_id": "bad-fact",
                    "question": "Q?",
                    "answer": "A",
                    "context": [["Title", ["Only sentence."]]],
                    "supporting_facts": [["Title", 4]],
                }
            ],
            "outside the article",
        ),
        (
            [
                {
                    "_id": "dup",
                    "question": "Q?",
                    "answer": "A",
                    "context": [["Title", ["Sentence."]]],
                    "supporting_facts": [],
                },
                {
                    "_id": "dup",
                    "question": "Q2?",
                    "answer": "B",
                    "context": [["Other", ["Sentence."]]],
                    "supporting_facts": [],
                },
            ],
            "Duplicate",
        ),
    ],
)
def test_malformed_records_raise_value_error(tmp_path: Path, payload: object, match: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_hotpotqa(path)


@pytest.mark.unit
def test_invalid_json_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_hotpotqa(path)


def _pool(n: int) -> list[BenchmarkExample]:
    return [
        create_synthetic_benchmark_example(example_id=f"id-{index:03d}", answer=f"a-{index}")
        for index in range(n)
    ]


@pytest.mark.unit
def test_select_sample_is_repeatable_and_seed_sensitive() -> None:
    examples = _pool(12)

    first = select_sample(examples, limit=5, seed=42)
    second = select_sample(examples, limit=5, seed=42)
    other = select_sample(list(reversed(examples)), limit=5, seed=7)

    assert [item.example_id for item in first] == [item.example_id for item in second]
    assert len(first) == 5
    assert len({item.example_id for item in first}) == 5
    assert [item.example_id for item in first] != [item.example_id for item in other]
    assert [item.example_id for item in examples] == [f"id-{index:03d}" for index in range(12)]


@pytest.mark.unit
def test_select_sample_covers_full_pool_when_limit_exceeds_size() -> None:
    examples = _pool(4)
    chosen = select_sample(examples, limit=250, seed=42)
    assert sorted(item.example_id for item in chosen) == [item.example_id for item in examples]
    again = select_sample(examples, limit=250, seed=42)
    assert [item.example_id for item in chosen] == [item.example_id for item in again]


@pytest.mark.unit
@pytest.mark.parametrize("limit", [0, -3])
def test_select_sample_rejects_non_positive_limit(limit: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        select_sample(_pool(2), limit=limit)


@pytest.mark.unit
def test_select_sample_rejects_duplicate_ids() -> None:
    examples = [create_synthetic_benchmark_example("same"), create_synthetic_benchmark_example("same")]
    with pytest.raises(ValueError, match="duplicate"):
        select_sample(examples, limit=1, seed=42)


@pytest.mark.unit
def test_loaded_passages_are_runtime_passages(tiny_fixture_path: Path) -> None:
    example = load_hotpotqa(tiny_fixture_path)[0]
    assert all(isinstance(passage, Passage) for passage in example.passages)
    question_input = to_question_input(example)
    assert question_input.example_id == example.example_id
    assert all(passage.example_id == example.example_id for passage in question_input.passages)
