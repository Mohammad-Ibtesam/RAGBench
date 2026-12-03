"""Unit tests for Agentic RAG Orchestrator (Milestone 13)."""

from __future__ import annotations

from typing import Any

import pytest

from rag_benchmark.agentic_rag.orchestrator import AgenticRAGPipeline
from rag_benchmark.ingestion.hotpotqa import to_question_input
from rag_benchmark.llm.base import LLMError
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.retrieval.embeddings import FakeEmbeddingModel
from rag_benchmark.retrieval.retriever import DenseRetriever
from rag_benchmark.schemas import (
    BenchmarkExample,
    Passage,
    QuestionInput,
    RAGRunResult,
    RetrievalResult,
    SupportingFact,
)


class _TargetedFakeRetriever:
    """Deterministic retriever returning passages matching keywords in query."""

    def __init__(self, query_to_ids: dict[str, list[str]] | None = None) -> None:
        self.query_to_ids = query_to_ids or {}
        self.call_history: list[dict[str, Any]] = []

    def retrieve(
        self,
        question_input: QuestionInput,
        query: str,
        k: int = 5,
        round_number: int = 1,
    ) -> list[RetrievalResult]:
        self.call_history.append(
            {
                "example_id": question_input.example_id,
                "query": query,
                "k": k,
                "round_number": round_number,
            }
        )
        by_id = {p.passage_id: p for p in question_input.passages}
        selected: list[Passage] = []

        if query in self.query_to_ids:
            for pid in self.query_to_ids[query]:
                if pid in by_id:
                    selected.append(by_id[pid])
        else:
            q_tokens = set(query.lower().split())
            scored = sorted(
                question_input.passages,
                key=lambda p: (
                    -len(q_tokens & set(p.text.lower().split())),
                    p.passage_id,
                ),
            )
            selected = scored[:k]

        return [
            RetrievalResult(
                passage=p,
                score=1.0 - idx * 0.1,
                rank=idx + 1,
                query=query,
                retrieval_round=round_number,
            )
            for idx, p in enumerate(selected[:k])
        ]


def _multi_hop_question_input() -> QuestionInput:
    passages = [
        Passage(
            passage_id="ex1_p0",
            example_id="ex1",
            title="Inception",
            text="Inception\nInception is a 2010 film directed by Christopher Nolan.",
            sentence_indices=[0],
        ),
        Passage(
            passage_id="ex1_p1",
            example_id="ex1",
            title="Christopher Nolan",
            text="Christopher Nolan\nChristopher Nolan was born in Westminster, London.",
            sentence_indices=[0],
        ),
        Passage(
            passage_id="ex1_p2",
            example_id="ex1",
            title="Distractor",
            text="Distractor\nUnrelated film trivia.",
            sentence_indices=[0],
        ),
    ]
    return QuestionInput(
        example_id="ex1",
        question="Where was the director of Inception born?",
        passages=passages,
    )


@pytest.mark.unit
def test_orchestrator_success_without_retry() -> None:
    q_input = _multi_hop_question_input()
    retriever = _TargetedFakeRetriever(
        {
            "Who directed Inception?": ["ex1_p0"],
            "Where was Christopher Nolan born?": ["ex1_p1"],
        }
    )
    llm = FakeLLMClient(
        canned_responses=[
            # 1. Planner
            {
                "question_type": "multi_hop",
                "sub_questions": [
                    "Who directed Inception?",
                    "Where was Christopher Nolan born?",
                ],
                "reasoning_note": "Two-hop lookup.",
            },
            # 2. Evidence check round 1 (all supported)
            {
                "assessments": [
                    {
                        "sub_question": "Who directed Inception?",
                        "status": "supported",
                        "retrieved_passage_ids": ["ex1_p0"],
                        "notes": "Nolan directed Inception.",
                    },
                    {
                        "sub_question": "Where was Christopher Nolan born?",
                        "status": "supported",
                        "retrieved_passage_ids": ["ex1_p1"],
                        "notes": "Born in Westminster, London.",
                    },
                ],
                "missing_information": [],
                "is_sufficient": True,
            },
            # 3. Synthesizer
            {
                "answer": "Westminster, London [Passage: ex1_p0] [Passage: ex1_p1].",
                "cited_passage_ids": ["ex1_p0", "ex1_p1"],
                "is_partial": False,
                "limitation_note": None,
            },
            # 4. Verifier
            {
                "status": "verified",
                "unsupported_claims": [],
                "missing_parts": [],
                "contradictions": [],
                "suggested_query": None,
                "notes": "Verified.",
            },
        ]
    )

    pipeline = AgenticRAGPipeline(retriever=retriever, llm=llm, max_rounds=3, k=5)
    result = pipeline.run(q_input)

    assert isinstance(result, RAGRunResult)
    assert result.error is None
    assert result.system_name == "agentic"
    assert result.answer == "Westminster, London [Passage: ex1_p0] [Passage: ex1_p1]."
    assert result.source_passage_ids == ["ex1_p0", "ex1_p1"]
    assert result.metrics["retrieval_rounds"] == 1
    assert result.metrics["retrieval_calls"] == 2
    assert result.metrics["llm_calls"] == 4
    assert len(llm.call_history) == 4
    assert result.metrics["total_tokens"] is not None
    assert result.metrics["total_tokens"] > 0
    assert result.trace["verification"]["status"] == "verified"


@pytest.mark.unit
def test_orchestrator_missing_evidence_then_successful_retry() -> None:
    q_input = _multi_hop_question_input()
    retriever = _TargetedFakeRetriever(
        {
            "Where was the director of Inception born?": ["ex1_p0"],
            "Where was Christopher Nolan born?": ["ex1_p1"],
        }
    )
    llm = FakeLLMClient(
        canned_responses=[
            # 1. Planner
            {
                "question_type": "multi_hop",
                "sub_questions": ["Where was the director of Inception born?"],
                "reasoning_note": "Initial query.",
            },
            # 2. Evidence check round 1 (missing Nolan birthplace)
            {
                "assessments": [
                    {
                        "sub_question": "Where was the director of Inception born?",
                        "status": "insufficient",
                        "retrieved_passage_ids": ["ex1_p0"],
                        "notes": "Found director is Christopher Nolan, need birthplace.",
                    }
                ],
                "missing_information": ["Christopher Nolan birthplace"],
                "is_sufficient": False,
            },
            # 3. Query rewriter
            {
                "rewritten_queries": ["Where was Christopher Nolan born?"],
                "rationale": "Search for Nolan's birthplace.",
            },
            # 4. Evidence check round 2 (now supported)
            {
                "assessments": [
                    {
                        "sub_question": "Where was the director of Inception born?",
                        "status": "supported",
                        "retrieved_passage_ids": ["ex1_p0", "ex1_p1"],
                        "notes": "All facts found.",
                    }
                ],
                "missing_information": [],
                "is_sufficient": True,
            },
            # 5. Synthesizer
            {
                "answer": "Westminster, London [Passage: ex1_p0] [Passage: ex1_p1].",
                "cited_passage_ids": ["ex1_p0", "ex1_p1"],
                "is_partial": False,
                "limitation_note": None,
            },
            # 6. Verifier
            {
                "status": "verified",
                "unsupported_claims": [],
                "missing_parts": [],
                "contradictions": [],
                "suggested_query": None,
                "notes": "Verified after retry.",
            },
        ]
    )

    pipeline = AgenticRAGPipeline(retriever=retriever, llm=llm, max_rounds=3, k=5)
    result = pipeline.run(q_input)

    assert result.error is None
    assert result.answer == "Westminster, London [Passage: ex1_p0] [Passage: ex1_p1]."
    assert result.metrics["retrieval_rounds"] == 2
    assert result.metrics["retrieval_calls"] == 2
    assert result.metrics["llm_calls"] == 6
    assert len(llm.call_history) == 6
    assert result.trace["query_history"] == [
        "Where was the director of Inception born?",
        "Where was Christopher Nolan born?",
    ]


@pytest.mark.unit
def test_orchestrator_retry_budget_exhausted_returns_partial_or_abstains() -> None:
    q_input = _multi_hop_question_input()
    retriever = _TargetedFakeRetriever(
        {
            "Initial query": ["ex1_p0"],
            "Retry query 1": ["ex1_p2"],
        }
    )

    # Case A: Partial supported answer returned when budget exhausted
    llm_partial = FakeLLMClient(
        canned_responses=[
            {"question_type": "multi_hop", "sub_questions": ["Initial query"], "reasoning_note": "P"},
            {
                "assessments": [
                    {
                        "sub_question": "Initial query",
                        "status": "insufficient",
                        "retrieved_passage_ids": ["ex1_p0"],
                        "notes": "Incomplete.",
                    }
                ],
                "missing_information": ["Birthplace"],
                "is_sufficient": False,
            },
            {"rewritten_queries": ["Retry query 1"], "rationale": "Retry."},
            {
                "answer": "Christopher Nolan directed Inception [Passage: ex1_p0], birthplace unknown.",
                "cited_passage_ids": ["ex1_p0"],
                "is_partial": True,
                "limitation_note": "Birthplace passage not found.",
            },
            {
                "status": "needs_retrieval",
                "unsupported_claims": [],
                "missing_parts": ["Birthplace"],
                "contradictions": [],
                "suggested_query": "Christopher Nolan birthplace",
                "notes": "Still missing birthplace.",
            },
        ]
    )

    pipeline_partial = AgenticRAGPipeline(retriever=retriever, llm=llm_partial, max_rounds=2)
    res_partial = pipeline_partial.run(q_input)

    assert res_partial.error is None
    assert res_partial.metrics["retrieval_rounds"] == 2
    assert res_partial.metrics["llm_calls"] == 5
    assert "Christopher Nolan directed Inception" in res_partial.answer
    assert res_partial.source_passage_ids == ["ex1_p0"]

    # Case B: Unsupported claim -> verifier CANNOT_VERIFY -> orchestrator abstains
    llm_abstain = FakeLLMClient(
        canned_responses=[
            {"question_type": "multi_hop", "sub_questions": ["Initial query"], "reasoning_note": "P"},
            {
                "assessments": [
                    {
                        "sub_question": "Initial query",
                        "status": "insufficient",
                        "retrieved_passage_ids": ["ex1_p0"],
                        "notes": "Incomplete.",
                    }
                ],
                "missing_information": ["Birthplace"],
                "is_sufficient": False,
            },
            {"rewritten_queries": ["Retry query 1"], "rationale": "Retry."},
            {
                "answer": "Christopher Nolan was born in Paris [Passage: ex1_p0].",
                "cited_passage_ids": ["ex1_p0"],
                "is_partial": False,
                "limitation_note": None,
            },
            {
                "status": "cannot_verify",
                "unsupported_claims": ["Born in Paris"],
                "missing_parts": [],
                "contradictions": [],
                "suggested_query": None,
                "notes": "Fabricated birthplace.",
            },
        ]
    )

    pipeline_abstain = AgenticRAGPipeline(retriever=retriever, llm=llm_abstain, max_rounds=2)
    res_abstain = pipeline_abstain.run(q_input)

    assert res_abstain.error is None
    assert res_abstain.answer == "Insufficient evidence."
    assert res_abstain.source_passage_ids == []


@pytest.mark.unit
def test_orchestrator_verifier_requests_recovery() -> None:
    q_input = _multi_hop_question_input()
    retriever = _TargetedFakeRetriever(
        {
            "Who directed Inception?": ["ex1_p0"],
            "Christopher Nolan birthplace": ["ex1_p1"],
        }
    )
    llm = FakeLLMClient(
        canned_responses=[
            # 1. Planner
            {
                "question_type": "lookup",
                "sub_questions": ["Who directed Inception?"],
                "reasoning_note": "Initial lookup.",
            },
            # 2. Evidence check prematurely marks sufficient
            {
                "assessments": [
                    {
                        "sub_question": "Who directed Inception?",
                        "status": "supported",
                        "retrieved_passage_ids": ["ex1_p0"],
                        "notes": "Found director.",
                    }
                ],
                "missing_information": [],
                "is_sufficient": True,
            },
            # 3. Initial synthesizer gives partial answer
            {
                "answer": "Directed by Christopher Nolan [Passage: ex1_p0].",
                "cited_passage_ids": ["ex1_p0"],
                "is_partial": True,
                "limitation_note": "Missing birthplace.",
            },
            # 4. Verifier detects missing part and requests recovery
            {
                "status": "needs_retrieval",
                "unsupported_claims": [],
                "missing_parts": ["Christopher Nolan birthplace"],
                "contradictions": [],
                "suggested_query": "Christopher Nolan birthplace",
                "notes": "Need birthplace to answer original question.",
            },
            # 5. Re-synthesis after recovery retrieval
            {
                "answer": "Westminster, London [Passage: ex1_p0] [Passage: ex1_p1].",
                "cited_passage_ids": ["ex1_p0", "ex1_p1"],
                "is_partial": False,
                "limitation_note": None,
            },
            # 6. Second verification passes
            {
                "status": "verified",
                "unsupported_claims": [],
                "missing_parts": [],
                "contradictions": [],
                "suggested_query": None,
                "notes": "Now complete and verified.",
            },
        ]
    )

    pipeline = AgenticRAGPipeline(retriever=retriever, llm=llm, max_rounds=3, max_llm_calls=10)
    result = pipeline.run(q_input)

    assert result.error is None
    assert result.answer == "Westminster, London [Passage: ex1_p0] [Passage: ex1_p1]."
    assert result.source_passage_ids == ["ex1_p0", "ex1_p1"]
    assert result.metrics["retrieval_rounds"] == 2
    assert result.metrics["retrieval_calls"] == 2
    assert result.metrics["llm_calls"] == 6
    assert "Christopher Nolan birthplace" in result.trace["query_history"]


@pytest.mark.unit
def test_orchestrator_enforces_max_llm_calls_budget() -> None:
    q_input = _multi_hop_question_input()
    retriever = _TargetedFakeRetriever({"Q1": ["ex1_p0"]})
    llm = FakeLLMClient(
        canned_responses=[
            {"question_type": "multi_hop", "sub_questions": ["Q1"], "reasoning_note": "P"},
            {
                "assessments": [
                    {
                        "sub_question": "Q1",
                        "status": "insufficient",
                        "retrieved_passage_ids": ["ex1_p0"],
                        "notes": "Need more.",
                    }
                ],
                "missing_information": ["Birthplace"],
                "is_sufficient": False,
            },
            {"rewritten_queries": ["Q2"], "rationale": "Retry."},
            # Extra responses that must never be reached due to max_llm_calls=3
            {
                "answer": "Should not be called",
                "cited_passage_ids": ["ex1_p0"],
                "is_partial": False,
                "limitation_note": None,
            },
        ]
    )

    pipeline = AgenticRAGPipeline(
        retriever=retriever,
        llm=llm,
        max_rounds=3,
        max_llm_calls=3,
    )
    result = pipeline.run(q_input)

    assert result.error is None
    assert result.metrics["llm_calls"] <= 3
    assert len(llm.call_history) <= 3
    assert result.answer == "Insufficient evidence."


@pytest.mark.unit
def test_orchestrator_handles_unrecoverable_llm_error() -> None:
    class _FailingLLM(FakeLLMClient):
        def generate(self, messages, *, temperature=0.0, response_schema=None):
            raise LLMError("Provider offline")

    pipeline = AgenticRAGPipeline(retriever=_TargetedFakeRetriever(), llm=_FailingLLM())
    result = pipeline.run(_multi_hop_question_input())

    assert result.error == "Provider offline"
    assert result.answer == ""
    assert result.source_passage_ids == []
    assert result.metrics["retrieval_calls"] == 0


@pytest.mark.unit
def test_orchestrator_prevents_gold_label_leakage_with_dense_retriever() -> None:
    passages = _multi_hop_question_input().passages
    example = BenchmarkExample(
        example_id="ex1",
        question="Where was the director of Inception born?",
        passages=passages,
        gold_answers=["SECRET_GOLD_CITY"],
        supporting_facts=[SupportingFact(title="Inception", sentence_idx=0)],
        supporting_document_ids=["ex1_p0"],
    )
    q_input = to_question_input(example)

    retriever = DenseRetriever(embedding_model=FakeEmbeddingModel(dimension=8))
    llm = FakeLLMClient(
        canned_responses=[
            {
                "question_type": "lookup",
                "sub_questions": ["Where was the director of Inception born?"],
                "reasoning_note": "Lookup.",
            },
            {
                "assessments": [
                    {
                        "sub_question": "Where was the director of Inception born?",
                        "status": "supported",
                        "retrieved_passage_ids": ["ex1_p0", "ex1_p1"],
                        "notes": "Found.",
                    }
                ],
                "missing_information": [],
                "is_sufficient": True,
            },
            {
                "answer": "Westminster, London [Passage: ex1_p1].",
                "cited_passage_ids": ["ex1_p1"],
                "is_partial": False,
                "limitation_note": None,
            },
            {
                "status": "verified",
                "unsupported_claims": [],
                "missing_parts": [],
                "contradictions": [],
                "suggested_query": None,
                "notes": "Verified.",
            },
        ]
    )

    pipeline = AgenticRAGPipeline(retriever=retriever, llm=llm, max_rounds=3, k=5)
    result = pipeline.run(q_input)

    assert result.error is None
    serialized_calls = str(llm.call_history)
    assert "SECRET_GOLD_CITY" not in serialized_calls
    assert "supporting_facts" not in serialized_calls


@pytest.mark.unit
def test_orchestrator_validates_init_params() -> None:
    retriever = _TargetedFakeRetriever()
    llm = FakeLLMClient()

    with pytest.raises(ValueError, match="max_rounds"):
        AgenticRAGPipeline(retriever=retriever, llm=llm, max_rounds=0)
    with pytest.raises(ValueError, match="max_sub_questions"):
        AgenticRAGPipeline(retriever=retriever, llm=llm, max_sub_questions=0)
    with pytest.raises(ValueError, match="k must be >= 1"):
        AgenticRAGPipeline(retriever=retriever, llm=llm, k=0)
    with pytest.raises(ValueError, match="max_llm_calls"):
        AgenticRAGPipeline(retriever=retriever, llm=llm, max_llm_calls=0)
