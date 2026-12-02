"""Unit tests for Answer Verifier (Milestone 12)."""

from __future__ import annotations

import pytest

from rag_benchmark.agentic_rag.verifier import verify_answer
from rag_benchmark.llm.base import LLMResponseFormatError
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.schemas import (
    DraftAnswer,
    EvidenceBundle,
    Passage,
    QuestionPlan,
    QuestionType,
    RetrievalResult,
    VerificationResult,
    VerificationStatus,
)


def _passage(pid: str, title: str, text: str, example_id: str = "ex1") -> Passage:
    return Passage(
        passage_id=pid,
        example_id=example_id,
        title=title,
        text=f"{title}\n{text}",
        sentence_indices=[0],
    )


def _bundle(passages: list[Passage], query: str = "q1") -> EvidenceBundle:
    bundle = EvidenceBundle()
    bundle.add_results(
        query,
        [
            RetrievalResult(
                passage=p,
                score=1.0 - idx * 0.1,
                rank=idx + 1,
                query=query,
                retrieval_round=1,
            )
            for idx, p in enumerate(passages)
        ],
    )
    return bundle


def _comparison_plan() -> QuestionPlan:
    return QuestionPlan(
        question_type=QuestionType.COMPARISON,
        sub_questions=[
            "What is Scott Derrickson's nationality?",
            "What is Ed Wood's nationality?",
        ],
        reasoning_note="Compare both nationalities.",
    )


@pytest.mark.unit
def test_verify_answer_supported_passes() -> None:
    plan = _comparison_plan()
    passages = [
        _passage("ex1_p0", "Scott Derrickson", "Scott Derrickson is an American director."),
        _passage("ex1_p1", "Ed Wood", "Ed Wood was an American filmmaker."),
    ]
    bundle = _bundle(passages)
    draft = DraftAnswer(
        answer="Yes, both Scott Derrickson and Ed Wood were American [Passage: ex1_p0] [Passage: ex1_p1].",
        cited_passage_ids=["ex1_p0", "ex1_p1"],
    )
    llm = FakeLLMClient(
        canned_responses=[
            {
                "status": "verified",
                "unsupported_claims": [],
                "missing_parts": [],
                "contradictions": [],
                "suggested_query": None,
                "notes": "All claims and citations match supplied passages.",
            }
        ]
    )

    result = verify_answer(
        "Were Scott Derrickson and Ed Wood of the same nationality?",
        plan,
        draft,
        bundle,
        llm,
    )

    assert isinstance(result, VerificationResult)
    assert result.status == VerificationStatus.VERIFIED
    assert result.unsupported_claims == []
    assert result.missing_parts == []
    assert result.contradictions == []
    assert result.suggested_query is None
    assert len(llm.call_history) == 1
    assert llm.call_history[0]["temperature"] == 0.0

    prompt_text = str(llm.call_history[0]["messages"])
    assert "What is Scott Derrickson's nationality?" in prompt_text
    assert "What is Ed Wood's nationality?" in prompt_text
    assert "gold_answers" not in prompt_text
    assert "supporting_facts" not in prompt_text


@pytest.mark.unit
def test_verify_answer_fabricated_date_or_name_fails() -> None:
    plan = QuestionPlan(
        question_type=QuestionType.LOOKUP,
        sub_questions=["When was Inception released?"],
        reasoning_note="Lookup release year.",
    )
    bundle = _bundle([_passage("ex1_p0", "Inception", "Inception is a 2010 film directed by Christopher Nolan.")])
    draft = DraftAnswer(
        answer="Inception was released in 1999 and directed by James Cameron [Passage: ex1_p0].",
        cited_passage_ids=["ex1_p0"],
    )
    # Even if LLM says "verified", non-empty unsupported_claims must force CANNOT_VERIFY
    llm = FakeLLMClient(
        canned_responses=[
            {
                "status": "verified",
                "unsupported_claims": ["Released in 1999", "Directed by James Cameron"],
                "missing_parts": [],
                "contradictions": [],
                "suggested_query": None,
                "notes": "Date and director do not match passage.",
            }
        ]
    )

    result = verify_answer("When was Inception released?", plan, draft, bundle, llm)

    assert result.status == VerificationStatus.CANNOT_VERIFY
    assert result.unsupported_claims == ["Released in 1999", "Directed by James Cameron"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "draft",
    [
        DraftAnswer(answer="Answer [Passage: ex1_p0].", cited_passage_ids=["unknown_99"]),
        DraftAnswer(answer="Answer [Passage: unknown_inline].", cited_passage_ids=[]),
    ],
)
def test_verify_answer_unknown_citation_fails_deterministically(draft: DraftAnswer) -> None:
    plan = _comparison_plan()
    bundle = _bundle([_passage("ex1_p0", "Scott Derrickson", "American director.")])
    llm = FakeLLMClient()

    result = verify_answer("Comparison?", plan, draft, bundle, llm)

    assert result.status == VerificationStatus.CANNOT_VERIFY
    assert any("unknown" in claim for claim in result.unsupported_claims)
    assert len(llm.call_history) == 0


@pytest.mark.unit
def test_verify_answer_missing_comparison_side_fails_with_needs_retrieval() -> None:
    plan = _comparison_plan()
    bundle = _bundle([_passage("ex1_p0", "Scott Derrickson", "Scott Derrickson is an American director.")])
    draft = DraftAnswer(
        answer="Scott Derrickson is American [Passage: ex1_p0].",
        cited_passage_ids=["ex1_p0"],
        is_partial=True,
        limitation_note="Ed Wood's nationality is missing.",
    )
    llm = FakeLLMClient(
        canned_responses=[
            {
                "status": "needs_retrieval",
                "unsupported_claims": [],
                "missing_parts": ["What is Ed Wood's nationality?"],
                "contradictions": [],
                "suggested_query": "Ed Wood nationality",
                "notes": "Second side of comparison is unanswered.",
            }
        ]
    )

    result = verify_answer(
        "Were Scott Derrickson and Ed Wood of the same nationality?",
        plan,
        draft,
        bundle,
        llm,
    )

    assert result.status == VerificationStatus.NEEDS_RETRIEVAL
    assert result.missing_parts == ["What is Ed Wood's nationality?"]
    assert result.suggested_query == "Ed Wood nationality"


@pytest.mark.unit
def test_verify_answer_surfaces_conflicting_evidence() -> None:
    plan = QuestionPlan(
        question_type=QuestionType.LOOKUP,
        sub_questions=["When was Entity X founded?"],
        reasoning_note="Lookup founding year.",
    )
    bundle = _bundle(
        [
            _passage("ex1_p0", "Source A", "Entity X was founded in 1995."),
            _passage("ex1_p1", "Source B", "Entity X was founded in 1998."),
        ]
    )
    draft = DraftAnswer(
        answer="Entity X was founded in 1995 [Passage: ex1_p0].",
        cited_passage_ids=["ex1_p0"],
    )
    llm = FakeLLMClient(
        canned_responses=[
            {
                "status": "cannot_verify",
                "unsupported_claims": [],
                "missing_parts": [],
                "contradictions": ["ex1_p0 states 1995 while ex1_p1 states 1998"],
                "suggested_query": None,
                "notes": "Conflicting dates across retrieved passages.",
            }
        ]
    )

    result = verify_answer("When was Entity X founded?", plan, draft, bundle, llm)

    assert result.status == VerificationStatus.CANNOT_VERIFY
    assert result.contradictions == ["ex1_p0 states 1995 while ex1_p1 states 1998"]


@pytest.mark.unit
def test_verify_answer_empty_evidence_fails_without_llm_call() -> None:
    plan = _comparison_plan()
    draft = DraftAnswer(answer="Insufficient evidence.", cited_passage_ids=[])
    llm = FakeLLMClient()

    result = verify_answer("Comparison?", plan, draft, EvidenceBundle(), llm)

    assert result.status == VerificationStatus.CANNOT_VERIFY
    assert result.missing_parts == plan.sub_questions
    assert len(llm.call_history) == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_response, match",
    [
        ("not json", "JSON"),
        ("[]", "JSON object"),
        ({"unsupported_claims": []}, "status"),
        ({"status": "approved"}, "Invalid verification status"),
        ({"status": "verified", "unsupported_claims": "none"}, "list"),
        ({"status": "verified", "missing_parts": [123]}, "string"),
        ({"status": "needs_retrieval", "suggested_query": 99}, "suggested_query"),
        ({"status": "verified", "notes": ["bad"]}, "notes"),
    ],
)
def test_verify_answer_rejects_malformed_output(bad_response: object, match: str) -> None:
    plan = _comparison_plan()
    bundle = _bundle([_passage("ex1_p0", "Scott Derrickson", "American director.")])
    draft = DraftAnswer(answer="American [Passage: ex1_p0].", cited_passage_ids=["ex1_p0"])
    llm = FakeLLMClient(canned_responses=[bad_response])  # type: ignore[list-item]

    with pytest.raises(LLMResponseFormatError, match=match):
        verify_answer("Comparison?", plan, draft, bundle, llm)


@pytest.mark.unit
def test_verify_answer_validates_inputs() -> None:
    plan = _comparison_plan()
    empty_plan = QuestionPlan(question_type=QuestionType.LOOKUP, sub_questions=[], reasoning_note="")
    draft = DraftAnswer(answer="Valid draft.")
    empty_draft = DraftAnswer(answer="   ")
    bundle = EvidenceBundle()
    llm = FakeLLMClient()

    with pytest.raises(ValueError, match="Question cannot be empty"):
        verify_answer("   ", plan, draft, bundle, llm)
    with pytest.raises(ValueError, match="at least one sub-question"):
        verify_answer("Valid?", empty_plan, draft, bundle, llm)
    with pytest.raises(ValueError, match="DraftAnswer.answer cannot be empty"):
        verify_answer("Valid?", plan, empty_draft, bundle, llm)
