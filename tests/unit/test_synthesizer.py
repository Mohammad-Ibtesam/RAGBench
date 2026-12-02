"""Unit tests for Answer Synthesizer (Milestone 11)."""

from __future__ import annotations

import pytest

from rag_benchmark.agentic_rag.synthesizer import synthesize_answer
from rag_benchmark.llm.base import LLMResponseFormatError
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.schemas import (
    DraftAnswer,
    EvidenceBundle,
    Passage,
    QuestionPlan,
    QuestionType,
    RetrievalResult,
)


def _bundle_from_passages(passages: list[Passage], query: str = "q1") -> EvidenceBundle:
    bundle = EvidenceBundle()
    results = [
        RetrievalResult(
            passage=p,
            score=1.0 - idx * 0.1,
            rank=idx + 1,
            query=query,
            retrieval_round=1,
        )
        for idx, p in enumerate(passages)
    ]
    bundle.add_results(query, results)
    return bundle


def _passage(pid: str, title: str, text: str, example_id: str = "ex1") -> Passage:
    return Passage(
        passage_id=pid,
        example_id=example_id,
        title=title,
        text=f"{title}\n{text}",
        sentence_indices=[0],
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "q_type, sub_questions, passages, canned_answer, expected_citations",
    [
        (
            QuestionType.MULTI_HOP,
            ["Who directed Inception?", "Where was Christopher Nolan born?"],
            [
                _passage("ex1_p0", "Inception", "Inception is a 2010 film directed by Christopher Nolan."),
                _passage("ex1_p1", "Christopher Nolan", "Christopher Nolan was born in Westminster, London."),
            ],
            {
                "answer": "Christopher Nolan was born in Westminster, London [Passage: ex1_p0] [Passage: ex1_p1].",
                "cited_passage_ids": ["ex1_p0", "ex1_p1"],
                "is_partial": False,
                "limitation_note": None,
            },
            ["ex1_p0", "ex1_p1"],
        ),
        (
            QuestionType.COMPARISON,
            ["What is Scott Derrickson's nationality?", "What is Ed Wood's nationality?"],
            [
                _passage("ex1_p0", "Scott Derrickson", "Scott Derrickson is an American director."),
                _passage("ex1_p1", "Ed Wood", "Ed Wood was an American filmmaker."),
            ],
            {
                "answer": "Yes, both Scott Derrickson and Ed Wood were American [Passage: ex1_p0] [Passage: ex1_p1].",
                "cited_passage_ids": ["ex1_p0", "ex1_p1"],
                "is_partial": False,
                "limitation_note": None,
            },
            ["ex1_p0", "ex1_p1"],
        ),
        (
            QuestionType.AGGREGATION,
            ["Which two cities hosted the 1984 and 1988 Summer Olympics?"],
            [
                _passage("ex1_p0", "1984 Summer Olympics", "Hosted in Los Angeles."),
                _passage("ex1_p1", "1988 Summer Olympics", "Hosted in Seoul."),
            ],
            {
                "answer": "Los Angeles and Seoul [Passage: ex1_p0] [Passage: ex1_p1].",
                "cited_passage_ids": ["ex1_p0", "ex1_p1"],
                "is_partial": False,
                "limitation_note": None,
            },
            ["ex1_p0", "ex1_p1"],
        ),
    ],
)
def test_synthesize_answer_multihop_comparison_aggregation(
    q_type: QuestionType,
    sub_questions: list[str],
    passages: list[Passage],
    canned_answer: dict[str, object],
    expected_citations: list[str],
) -> None:
    plan = QuestionPlan(
        question_type=q_type,
        sub_questions=sub_questions,
        reasoning_note="Structured plan.",
    )
    bundle = _bundle_from_passages(passages)
    llm = FakeLLMClient(canned_responses=[canned_answer])

    draft = synthesize_answer("Synthesize test question?", plan, bundle, llm)

    assert isinstance(draft, DraftAnswer)
    assert draft.answer == canned_answer["answer"]
    assert draft.cited_passage_ids == expected_citations
    assert draft.is_partial is False
    assert draft.limitation_note is None
    assert len(llm.call_history) == 1
    assert llm.call_history[0]["temperature"] == 0.0

    prompt_text = str(llm.call_history[0]["messages"])
    for p in passages:
        assert p.passage_id in prompt_text
        assert p.title in prompt_text
    for sq in sub_questions:
        assert sq in prompt_text
    assert "gold_answers" not in prompt_text
    assert "supporting_facts" not in prompt_text


@pytest.mark.unit
def test_synthesize_answer_partial_evidence() -> None:
    plan = QuestionPlan(
        question_type=QuestionType.COMPARISON,
        sub_questions=["What is A's nationality?", "What is B's nationality?"],
        reasoning_note="Compare A and B.",
    )
    passages = [_passage("ex1_p0", "Person A", "Person A is Canadian.")]
    bundle = _bundle_from_passages(passages)
    llm = FakeLLMClient(
        canned_responses=[
            {
                "answer": "Person A is Canadian [Passage: ex1_p0], but Person B's nationality is missing.",
                "cited_passage_ids": ["ex1_p0", "ex1_p0"],
                "is_partial": True,
                "limitation_note": "No passage provides Person B's nationality.",
            }
        ]
    )

    draft = synthesize_answer("Are Person A and Person B the same nationality?", plan, bundle, llm)

    assert draft.is_partial is True
    assert draft.limitation_note == "No passage provides Person B's nationality."
    assert draft.cited_passage_ids == ["ex1_p0"]


@pytest.mark.unit
def test_synthesize_answer_no_evidence_abstains_without_llm_call() -> None:
    plan = QuestionPlan(
        question_type=QuestionType.LOOKUP,
        sub_questions=["Who founded Acme Corp?"],
        reasoning_note="Single lookup.",
    )
    empty_bundle = EvidenceBundle()
    llm = FakeLLMClient()

    draft = synthesize_answer("Who founded Acme Corp?", plan, empty_bundle, llm)

    assert draft.answer == "Insufficient evidence."
    assert draft.cited_passage_ids == []
    assert draft.is_partial is True
    assert draft.limitation_note is not None
    assert len(llm.call_history) == 0


@pytest.mark.unit
def test_synthesize_answer_merges_valid_inline_citations() -> None:
    plan = QuestionPlan(
        question_type=QuestionType.LOOKUP,
        sub_questions=["Who wrote Dune?"],
        reasoning_note="Lookup.",
    )
    bundle = _bundle_from_passages(
        [_passage("ex1_p0", "Dune", "Dune was written by Frank Herbert.")]
    )
    llm = FakeLLMClient(
        canned_responses=[
            {
                "answer": "Frank Herbert wrote Dune [Passage: ex1_p0].",
                "cited_passage_ids": [],
                "is_partial": False,
                "limitation_note": None,
            }
        ]
    )

    draft = synthesize_answer("Who wrote Dune?", plan, bundle, llm)
    assert draft.cited_passage_ids == ["ex1_p0"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_response, match",
    [
        ("not json", "JSON"),
        ("[]", "JSON object"),
        ({"cited_passage_ids": [], "is_partial": False}, "answer"),
        ({"answer": "   ", "cited_passage_ids": [], "is_partial": False}, "answer"),
        ({"answer": "Ans.", "cited_passage_ids": "ex1_p0", "is_partial": False}, "list"),
        ({"answer": "Ans.", "cited_passage_ids": [123], "is_partial": False}, "string"),
        ({"answer": "Ans.", "cited_passage_ids": ["unknown_id"], "is_partial": False}, "unknown passage_id"),
        (
            {
                "answer": "Ans [Passage: unknown_inline].",
                "cited_passage_ids": ["ex1_p0"],
                "is_partial": False,
            },
            "unknown inline passage_id",
        ),
        ({"answer": "Ans.", "cited_passage_ids": ["ex1_p0"], "is_partial": "yes"}, "boolean"),
        (
            {
                "answer": "Ans.",
                "cited_passage_ids": ["ex1_p0"],
                "is_partial": True,
                "limitation_note": 42,
            },
            "limitation_note",
        ),
    ],
)
def test_synthesize_answer_rejects_malformed_or_unknown_citations(
    bad_response: object, match: str
) -> None:
    plan = QuestionPlan(
        question_type=QuestionType.LOOKUP,
        sub_questions=["Who wrote Dune?"],
        reasoning_note="Lookup.",
    )
    bundle = _bundle_from_passages(
        [_passage("ex1_p0", "Dune", "Dune was written by Frank Herbert.")]
    )
    llm = FakeLLMClient(canned_responses=[bad_response])  # type: ignore[list-item]

    with pytest.raises(LLMResponseFormatError, match=match):
        synthesize_answer("Who wrote Dune?", plan, bundle, llm)


@pytest.mark.unit
def test_synthesize_answer_validates_inputs() -> None:
    plan = QuestionPlan(
        question_type=QuestionType.LOOKUP,
        sub_questions=["Q?"],
        reasoning_note="Lookup.",
    )
    empty_plan = QuestionPlan(
        question_type=QuestionType.LOOKUP,
        sub_questions=[],
        reasoning_note="Empty.",
    )
    bundle = EvidenceBundle()
    llm = FakeLLMClient()

    with pytest.raises(ValueError, match="empty"):
        synthesize_answer("   ", plan, bundle, llm)
    with pytest.raises(ValueError, match="at least one sub-question"):
        synthesize_answer("Valid question?", empty_plan, bundle, llm)


@pytest.mark.unit
def test_synthesize_answer_handles_raw_non_json_from_client() -> None:
    class _RawTextLLM(FakeLLMClient):
        def generate(self, messages, *, temperature=0.0, response_schema=None):
            return super().generate(messages, temperature=temperature, response_schema=None)

    plan = QuestionPlan(
        question_type=QuestionType.LOOKUP,
        sub_questions=["Who wrote Dune?"],
        reasoning_note="Lookup.",
    )
    bundle = _bundle_from_passages(
        [_passage("ex1_p0", "Dune", "Dune was written by Frank Herbert.")]
    )
    llm = _RawTextLLM(canned_responses=["not json"])

    with pytest.raises(LLMResponseFormatError, match="invalid JSON"):
        synthesize_answer("Who wrote Dune?", plan, bundle, llm)
