"""Unit tests for shared data contracts and schemas."""

from __future__ import annotations

import pytest

from rag_benchmark.schemas import (
    BenchmarkExample,
    EvidenceStatus,
    Passage,
    QuestionInput,
    QuestionPlan,
    QuestionType,
    RetrievalResult,
    SupportingFact,
    VerificationStatus,
)
from tests.fixtures.synthetic_examples import (
    create_synthetic_benchmark_example,
    create_synthetic_passage,
)


@pytest.mark.unit
def test_passage_creation_and_attributes() -> None:
    p = create_synthetic_passage("q_1", "Article One", "Some text body.", 0)
    assert p.example_id == "q_1"
    assert p.title == "Article One"
    assert p.text == "Some text body."
    assert p.passage_id == "q_1_article_one_0"
    assert p.to_dict()["passage_id"] == "q_1_article_one_0"


@pytest.mark.unit
def test_question_input_leakage_prevention() -> None:
    """Ensure QuestionInput strictly rejects passages belonging to other questions."""
    p_valid = create_synthetic_passage("q_1", "Title A", "Text A", 0)
    p_alien = create_synthetic_passage("q_2", "Title B", "Text B", 0)

    # Valid container passes
    qi = QuestionInput(example_id="q_1", question="What?", passages=[p_valid])
    assert len(qi.passages) == 1

    # Passage from another question raises ValueError
    with pytest.raises(ValueError, match="Passage leakage detected"):
        QuestionInput(example_id="q_1", question="What?", passages=[p_valid, p_alien])


@pytest.mark.unit
def test_benchmark_example_to_question_input_strips_gold_labels() -> None:
    """Verify that conversion to QuestionInput strips gold answers and annotations."""
    example = create_synthetic_benchmark_example(
        example_id="q_test",
        question="Is this a test?",
        answer="affirmative",
    )
    assert example.gold_answers == ["affirmative"]
    assert len(example.supporting_facts) == 2

    # Strip to runtime input
    q_input = example.to_question_input()
    assert isinstance(q_input, QuestionInput)
    assert q_input.example_id == "q_test"
    assert q_input.question == "Is this a test?"

    # Runtime input must not have gold fields
    assert not hasattr(q_input, "gold_answers")
    assert not hasattr(q_input, "supporting_facts")
    assert not hasattr(q_input, "supporting_document_ids")


@pytest.mark.unit
def test_retrieval_result_ordering_and_fields() -> None:
    p = create_synthetic_passage("q_1", "Article", "Body", 0)
    res = RetrievalResult(passage=p, score=0.88, rank=1, query="test query", retrieval_round=1)
    assert res.score == 0.88
    assert res.rank == 1
    assert res.query == "test query"
    d = res.to_dict()
    assert d["score"] == 0.88
    assert d["passage"]["passage_id"] == p.passage_id


@pytest.mark.unit
def test_enum_values() -> None:
    assert QuestionType.LOOKUP.value == "lookup"
    assert QuestionType.MULTI_HOP.value == "multi_hop"
    assert EvidenceStatus.SUPPORTED.value == "supported"
    assert EvidenceStatus.CONFLICTING.value == "conflicting"
    assert VerificationStatus.VERIFIED.value == "verified"
    assert VerificationStatus.NEEDS_RETRIEVAL.value == "needs_retrieval"
