"""Tests for article-level HotpotQA supporting evidence metrics."""

from __future__ import annotations

import pytest

from rag_benchmark.evaluation.retrieval_metrics import supporting_fact_metrics
from rag_benchmark.schemas import Passage, SupportingFact


@pytest.mark.unit
def test_supporting_fact_metrics_scores_unique_article_titles() -> None:
    gold = [
        SupportingFact(title="Article A", sentence_idx=0),
        SupportingFact(title="Article A", sentence_idx=2),
        SupportingFact(title="Article B", sentence_idx=1),
    ]

    metrics = supporting_fact_metrics(
        ["Article A", "Article C"],
        gold,
    )

    assert metrics == {
        "supporting_fact_precision": 0.5,
        "supporting_fact_recall": 0.5,
        "supporting_fact_f1": 0.5,
    }


@pytest.mark.unit
def test_supporting_fact_metrics_maps_passage_ids_to_passage_objects() -> None:
    passage = Passage(
        passage_id="ex-article-a",
        example_id="ex",
        title="Article A",
        text="Article A has multiple sentences.",
        sentence_indices=[0, 1],
    )

    metrics = supporting_fact_metrics(
        ["ex-article-a", "ex-article-a"],
        [SupportingFact(title="Article A", sentence_idx=1)],
        {"ex-article-a": passage},
    )

    assert metrics["supporting_fact_precision"] == 1.0
    assert metrics["supporting_fact_recall"] == 1.0
    assert metrics["supporting_fact_f1"] == 1.0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("retrieved", "gold", "expected"),
    [
        ([], [], 1.0),
        (["Article A"], [], 0.0),
        ([], [SupportingFact(title="Article A", sentence_idx=0)], 0.0),
    ],
)
def test_supporting_fact_metrics_empty_inputs(
    retrieved: list[str],
    gold: list[SupportingFact],
    expected: float,
) -> None:
    metrics = supporting_fact_metrics(retrieved, gold)

    assert metrics["supporting_fact_precision"] == expected
    assert metrics["supporting_fact_recall"] == expected
    assert metrics["supporting_fact_f1"] == expected


@pytest.mark.unit
def test_supporting_fact_metrics_rejects_unsupported_item_types() -> None:
    with pytest.raises(TypeError, match="Passage objects or strings"):
        supporting_fact_metrics([object()], [])
