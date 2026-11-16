"""Synthetic benchmark examples and passage factories for offline testing."""

from __future__ import annotations

from rag_benchmark.schemas import (
    BenchmarkExample,
    Passage,
    QuestionInput,
    SupportingFact,
)


def create_synthetic_passage(
    example_id: str,
    title: str,
    text: str,
    index: int = 0,
) -> Passage:
    """Create a synthetic Passage for unit and integration testing."""
    passage_id = f"{example_id}_{title.lower().replace(' ', '_')}_{index}"
    return Passage(
        passage_id=passage_id,
        example_id=example_id,
        title=title,
        text=text,
        sentence_indices=[0],
        metadata={"source": "synthetic_fixture"},
    )


def create_synthetic_benchmark_example(
    example_id: str = "example_001",
    question: str = "Were Scott Derrickson and Ed Wood of the same nationality?",
    answer: str = "yes",
) -> BenchmarkExample:
    """Create a synthetic BenchmarkExample with candidate passages and gold labels."""
    p1 = create_synthetic_passage(
        example_id=example_id,
        title="Scott Derrickson",
        text="Scott Derrickson is an American director.",
        index=0,
    )
    p2 = create_synthetic_passage(
        example_id=example_id,
        title="Ed Wood",
        text="Ed Wood was an American filmmaker.",
        index=1,
    )
    p3 = create_synthetic_passage(
        example_id=example_id,
        title="Distractor Cinema",
        text="A British director made distinct historical dramas.",
        index=2,
    )

    return BenchmarkExample(
        example_id=example_id,
        question=question,
        passages=[p1, p2, p3],
        dataset_name="hotpotqa",
        gold_answers=[answer],
        supporting_facts=[
            SupportingFact(title="Scott Derrickson", sentence_idx=0),
            SupportingFact(title="Ed Wood", sentence_idx=0),
        ],
        supporting_document_ids=[p1.passage_id, p2.passage_id],
        question_type_gold="comparison",
        metadata={"fixture": True},
    )


def create_synthetic_question_input(
    example_id: str = "example_001",
) -> QuestionInput:
    """Create a clean synthetic QuestionInput without any gold annotations."""
    example = create_synthetic_benchmark_example(example_id=example_id)
    return example.to_question_input()
