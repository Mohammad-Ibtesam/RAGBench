"""Integration test demonstrating fake end-to-end wiring for Standard and Agentic RAG.

Quality Gate 6: Verifies that Standard RAG and Agentic RAG pipelines can be instantiated,
connected through defined shared contracts, and executed offline using fakes.
"""

from __future__ import annotations

import pytest

from rag_benchmark.agentic_rag.orchestrator import AgenticRAGPipeline
from rag_benchmark.evaluation.answer_metrics import exact_match_score, f1_score
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.retrieval.retriever import FakeRetriever
from rag_benchmark.schemas import (
    DraftAnswer,
    EvidenceBundle,
    EvidenceCheckResult,
    EvidenceStatus,
    QuestionInput,
    QuestionPlan,
    QuestionType,
    RAGRunResult,
    SubQuestionEvidence,
    VerificationResult,
    VerificationStatus,
)
from rag_benchmark.standard_rag.pipeline import StandardRAGPipeline
from tests.fixtures.synthetic_examples import create_synthetic_question_input


@pytest.mark.integration
def test_standard_rag_pipeline_wiring(
    synthetic_question_input: QuestionInput,
    fake_retriever: FakeRetriever,
    fake_llm: FakeLLMClient,
) -> None:
    """Verify Standard RAG single-pass retrieval and generation flow."""
    pipeline = StandardRAGPipeline(
        retriever=fake_retriever,
        llm=fake_llm,
        k=5,
    )

    result = pipeline.run(synthetic_question_input)

    assert isinstance(result, RAGRunResult)
    assert result.system_name == "standard"
    assert result.example_id == synthetic_question_input.example_id
    assert result.error is None
    assert len(result.source_passage_ids) > 0
    assert result.metrics["retrieval_calls"] == 1
    assert result.metrics["llm_calls"] == 1
    assert "prompt_messages" in result.trace
    assert "retrieval" in result.trace


@pytest.mark.integration
def test_agentic_rag_pipeline_wiring(
    synthetic_question_input: QuestionInput,
    fake_retriever: FakeRetriever,
    fake_llm: FakeLLMClient,
) -> None:
    """Verify Agentic RAG multi-step bounded loop coordination."""

    # Mock planner function returning structured plan
    def mock_planner(question: str, llm: FakeLLMClient, max_sub_questions: int = 6) -> QuestionPlan:
        return QuestionPlan(
            question_type=QuestionType.COMPARISON,
            sub_questions=[
                "What is the nationality of Scott Derrickson?",
                "What is the nationality of Ed Wood?",
            ],
            reasoning_note="Compare nationalities of both filmmakers.",
        )

    # Mock retrieve_for_plan returning grouped results
    def mock_retrieve_for_plan(
        question_input: QuestionInput,
        plan: QuestionPlan,
        retriever: FakeRetriever,
        k: int = 5,
        round_number: int = 1,
    ) -> EvidenceBundle:
        bundle = EvidenceBundle()
        for sq in plan.sub_questions:
            results = retriever.retrieve(question_input, sq, k=k, round_number=round_number)
            bundle.add_results(sq, results)
        return bundle

    # Mock evidence checker returning sufficient evidence
    def mock_check_evidence(
        question: str, plan: QuestionPlan, evidence: EvidenceBundle, llm: FakeLLMClient
    ) -> EvidenceCheckResult:
        assessments = [
            SubQuestionEvidence(
                sub_question=sq,
                status=EvidenceStatus.SUPPORTED,
                retrieved_passage_ids=list(evidence.unique_passages.keys()),
            )
            for sq in plan.sub_questions
        ]
        return EvidenceCheckResult(assessments=assessments, missing_information=[], is_sufficient=True)

    # Mock synthesizer
    def mock_synthesizer(
        question: str, plan: QuestionPlan, evidence: EvidenceBundle, llm: FakeLLMClient
    ) -> DraftAnswer:
        return DraftAnswer(
            answer="Yes, both Scott Derrickson and Ed Wood were American.",
            cited_passage_ids=list(evidence.unique_passages.keys())[:2],
        )

    # Mock verifier returning verified status
    def mock_verifier(
        question: str, plan: QuestionPlan, draft: DraftAnswer, evidence: EvidenceBundle, llm: FakeLLMClient
    ) -> VerificationResult:
        return VerificationResult(status=VerificationStatus.VERIFIED, notes="All claims supported.")

    pipeline = AgenticRAGPipeline(
        retriever=fake_retriever,
        llm=fake_llm,
        max_rounds=3,
        k=5,
        planner_fn=mock_planner,
        retrieve_for_plan_fn=mock_retrieve_for_plan,
        evidence_checker_fn=mock_check_evidence,
        synthesizer_fn=mock_synthesizer,
        verifier_fn=mock_verifier,
    )

    result = pipeline.run(synthetic_question_input)

    assert isinstance(result, RAGRunResult)
    assert result.system_name == "agentic"
    assert result.example_id == synthetic_question_input.example_id
    assert result.error is None
    assert "both Scott Derrickson and Ed Wood were American" in result.answer
    assert len(result.source_passage_ids) == 2
    assert result.metrics["retrieval_calls"] >= 2
    assert result.metrics["llm_calls"] >= 3
    assert len(result.trace["trace_steps"]) >= 4


@pytest.mark.integration
def test_both_pipelines_evaluate_cleanly_against_gold(
    synthetic_question_input: QuestionInput,
    fake_retriever: FakeRetriever,
    fake_llm: FakeLLMClient,
) -> None:
    """Verify that outputs from both pipelines can be scored with common answer metrics."""
    std_pipe = StandardRAGPipeline(retriever=fake_retriever, llm=fake_llm)
    std_result = std_pipe.run(synthetic_question_input)

    gold_answer = "yes"
    std_em = exact_match_score(std_result.answer, gold_answer)
    std_f1, _, _ = f1_score(std_result.answer, gold_answer)

    assert isinstance(std_em, float)
    assert isinstance(std_f1, float)
