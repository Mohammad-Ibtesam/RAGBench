"""Unit tests for Agent Planner (Milestone 8)."""

from __future__ import annotations

import pytest

from rag_benchmark.agentic_rag.planner import plan_question
from rag_benchmark.llm.base import LLMResponseFormatError
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.schemas import QuestionType


@pytest.mark.unit
@pytest.mark.parametrize(
    "q_type, sub_questions, expected_type",
    [
        ("lookup", ["Who directed Inception?"], QuestionType.LOOKUP),
        (
            "multi_hop",
            ["Who directed Inception?", "Where was that director born?"],
            QuestionType.MULTI_HOP,
        ),
        (
            "comparison",
            ["What is Scott Derrickson's nationality?", "What is Ed Wood's nationality?"],
            QuestionType.COMPARISON,
        ),
        (
            "aggregation",
            ["Which films won Best Picture in 2020?", "Count the winners."],
            QuestionType.AGGREGATION,
        ),
    ],
)
def test_plan_question_supported_types(
    q_type: str, sub_questions: list[str], expected_type: QuestionType
) -> None:
    llm = FakeLLMClient(
        canned_responses=[
            {
                "question_type": q_type,
                "sub_questions": sub_questions,
                "reasoning_note": "Operational decomposition.",
            }
        ]
    )

    plan = plan_question("Sample question?", llm, max_sub_questions=3)
    assert plan.question_type == expected_type
    assert plan.sub_questions == sub_questions
    assert plan.reasoning_note == "Operational decomposition."
    assert len(llm.call_history) == 1
    assert llm.call_history[0]["temperature"] == 0.0
    prompt_text = str(llm.call_history[0]["messages"])
    assert "Sample question?" in prompt_text
    assert "gold_answers" not in prompt_text
    assert "supporting_facts" not in prompt_text


@pytest.mark.unit
def test_plan_question_deduplicates_and_enforces_limits() -> None:
    llm = FakeLLMClient(
        canned_responses=[
            {
                "question_type": "multi_hop",
                "sub_questions": ["Sub 1", "sub 1", "  ", "Sub 2", "Sub 3", "Sub 4"],
                "reasoning_note": "Note",
            }
        ]
    )
    plan = plan_question("Complex question?", llm, max_sub_questions=2)
    assert plan.sub_questions == ["Sub 1", "Sub 2"]

    lookup_llm = FakeLLMClient(
        canned_responses=[
            {
                "question_type": "lookup",
                "sub_questions": ["Simple question?", "Extra sub-question"],
                "reasoning_note": "Single hop",
            }
        ]
    )
    lookup_plan = plan_question("Simple question?", lookup_llm, max_sub_questions=3)
    assert lookup_plan.sub_questions == ["Simple question?"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_response",
    [
        "not json",
        "[]",
        {"question_type": "unknown_type", "sub_questions": ["Q1"]},
        {"question_type": "lookup", "sub_questions": []},
        {"question_type": "lookup", "sub_questions": ["", "   "]},
        {"question_type": "lookup", "sub_questions": "not-a-list"},
    ],
)
def test_plan_question_rejects_malformed_or_invalid_output(bad_response: object) -> None:
    llm = FakeLLMClient(canned_responses=[bad_response])  # type: ignore[list-item]
    with pytest.raises(LLMResponseFormatError):
        plan_question("Valid question?", llm)


@pytest.mark.unit
def test_plan_question_validates_inputs() -> None:
    llm = FakeLLMClient()
    with pytest.raises(ValueError, match="empty"):
        plan_question("   ", llm)
    with pytest.raises(ValueError, match="max_sub_questions"):
        plan_question("Valid?", llm, max_sub_questions=0)

