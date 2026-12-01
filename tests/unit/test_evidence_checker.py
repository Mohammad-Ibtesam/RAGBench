"""Unit tests for Evidence Retrieval and Checker (Milestone 9)."""

from __future__ import annotations

import pytest

from rag_benchmark.agentic_rag.evidence_checker import check_evidence, retrieve_for_plan
from rag_benchmark.llm.base import LLMResponseFormatError
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.retrieval.retriever import FakeRetriever
from rag_benchmark.schemas import (
    EvidenceBundle,
    EvidenceStatus,
    Passage,
    QuestionInput,
    QuestionPlan,
    QuestionType,
)


def _sample_question_input() -> QuestionInput:
    passages = [
        Passage(
            passage_id="ex1_p0",
            example_id="ex1",
            title="Scott Derrickson",
            text="Scott Derrickson is an American director.",
            sentence_indices=[0],
        ),
        Passage(
            passage_id="ex1_p1",
            example_id="ex1",
            title="Ed Wood",
            text="Ed Wood was an American filmmaker.",
            sentence_indices=[0],
        ),
    ]
    return QuestionInput(
        example_id="ex1",
        question="Were Scott Derrickson and Ed Wood of the same nationality?",
        passages=passages,
    )


def _sample_plan() -> QuestionPlan:
    return QuestionPlan(
        question_type=QuestionType.COMPARISON,
        sub_questions=[
            "What is Scott Derrickson's nationality?",
            "What is Ed Wood's nationality?",
        ],
        reasoning_note="Compare both nationalities.",
    )


@pytest.mark.unit
def test_retrieve_for_plan_groups_and_deduplicates_passages() -> None:
    q_input = _sample_question_input()
    plan = _sample_plan()
    retriever = FakeRetriever()

    bundle = retrieve_for_plan(q_input, plan, retriever, k=2, round_number=1)

    assert bundle.total_searches == 2
    assert len(bundle.unique_passages) == 2
    assert set(bundle.sub_question_results.keys()) == set(plan.sub_questions)
    assert len(retriever.call_history) == 2
    assert all(r.retrieval_round == 1 for res_list in bundle.sub_question_results.values() for r in res_list)


@pytest.mark.unit
def test_check_evidence_all_supported() -> None:
    q_input = _sample_question_input()
    plan = _sample_plan()
    bundle = retrieve_for_plan(q_input, plan, FakeRetriever(), k=2)

    llm = FakeLLMClient(
        canned_responses=[
            {
                "assessments": [
                    {
                        "sub_question": plan.sub_questions[0],
                        "status": "supported",
                        "retrieved_passage_ids": ["ex1_p0"],
                        "notes": "American director.",
                    },
                    {
                        "sub_question": plan.sub_questions[1],
                        "status": "supported",
                        "retrieved_passage_ids": ["ex1_p1"],
                        "notes": "American filmmaker.",
                    },
                ],
                "missing_information": [],
                "is_sufficient": True,
            }
        ]
    )

    result = check_evidence(q_input.question, plan, bundle, llm)
    assert result.is_sufficient is True
    assert result.missing_information == []
    assert [a.status for a in result.assessments] == [
        EvidenceStatus.SUPPORTED,
        EvidenceStatus.SUPPORTED,
    ]
    prompt_text = str(llm.call_history[0]["messages"])
    assert "gold_answers" not in prompt_text
    assert "supporting_facts" not in prompt_text


@pytest.mark.unit
@pytest.mark.parametrize(
    "second_status, missing, expected_sufficient",
    [
        ("insufficient", ["Ed Wood nationality"], False),
        ("conflicting", ["Resolve Ed Wood nationality conflict"], False),
    ],
)
def test_check_evidence_partly_supported_and_conflicting(
    second_status: str, missing: list[str], expected_sufficient: bool
) -> None:
    q_input = _sample_question_input()
    plan = _sample_plan()
    bundle = retrieve_for_plan(q_input, plan, FakeRetriever(), k=2)

    # Even if LLM claims is_sufficient=True, non-supported status must keep is_sufficient False
    llm = FakeLLMClient(
        canned_responses=[
            {
                "assessments": [
                    {
                        "sub_question": plan.sub_questions[0],
                        "status": "supported",
                        "retrieved_passage_ids": ["ex1_p0"],
                        "notes": "Supported.",
                    },
                    {
                        "sub_question": plan.sub_questions[1],
                        "status": second_status,
                        "retrieved_passage_ids": ["ex1_p1"],
                        "notes": "Needs more info.",
                    },
                ],
                "missing_information": missing,
                "is_sufficient": True,
            }
        ]
    )

    result = check_evidence(q_input.question, plan, bundle, llm)
    assert result.is_sufficient is expected_sufficient
    assert result.assessments[1].status == EvidenceStatus(second_status)
    assert result.missing_information == missing


@pytest.mark.unit
def test_check_evidence_empty_bundle_returns_not_found_without_llm_call() -> None:
    plan = _sample_plan()
    empty_bundle = EvidenceBundle()
    llm = FakeLLMClient()

    result = check_evidence("Were they same nationality?", plan, empty_bundle, llm)
    assert result.is_sufficient is False
    assert len(llm.call_history) == 0
    assert all(a.status == EvidenceStatus.NOT_FOUND for a in result.assessments)
    assert result.missing_information == plan.sub_questions


@pytest.mark.unit
def test_check_evidence_rejects_unknown_passage_ids() -> None:
    q_input = _sample_question_input()
    plan = _sample_plan()
    bundle = retrieve_for_plan(q_input, plan, FakeRetriever(), k=2)

    llm = FakeLLMClient(
        canned_responses=[
            {
                "assessments": [
                    {
                        "sub_question": plan.sub_questions[0],
                        "status": "supported",
                        "retrieved_passage_ids": ["nonexistent_passage_99"],
                        "notes": "Hallucinated ID.",
                    }
                ],
                "missing_information": [],
                "is_sufficient": True,
            }
        ]
    )

    with pytest.raises(LLMResponseFormatError, match="unknown passage_id"):
        check_evidence(q_input.question, plan, bundle, llm)

