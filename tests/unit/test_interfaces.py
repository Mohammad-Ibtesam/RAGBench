"""Interface and contract verification tests."""

from __future__ import annotations

import pytest

from rag_benchmark.agentic_rag.synthesizer import synthesize_answer
from rag_benchmark.agentic_rag.verifier import verify_answer
from rag_benchmark.config import AppConfig
from rag_benchmark.evaluation.comparison import compare_paired_runs
from rag_benchmark.evaluation.efficiency_metrics import calculate_efficiency_metrics
from rag_benchmark.evaluation.plots import (
    generate_answer_quality_plot,
    generate_efficiency_plot,
    generate_per_question_outcomes_plot,
)
from rag_benchmark.evaluation.retrieval_metrics import supporting_fact_metrics
from rag_benchmark.evaluation.statistics import mcnemar_test, paired_bootstrap_ci
from rag_benchmark.experiments.runner import run_experiment
from rag_benchmark.llm.base import LLMClient
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.llm.groq_client import GroqClient
from rag_benchmark.retrieval.embeddings import EmbeddingModel, FakeEmbeddingModel
from rag_benchmark.retrieval.retriever import DenseRetriever, FakeRetriever, Retriever
from rag_benchmark.schemas import DraftAnswer, EvidenceBundle, QuestionPlan, QuestionType


@pytest.mark.unit
def test_embedding_model_protocol_conformance() -> None:
    fake_model = FakeEmbeddingModel(dimension=8)
    assert isinstance(fake_model, EmbeddingModel)
    assert fake_model.dimension == 8
    assert fake_model.model_id == "fake-minilm-dim8"

    docs = fake_model.embed_documents(["hello world", "test"])
    assert len(docs) == 2
    assert len(docs[0]) == 8
    q_vec = fake_model.embed_query("query")
    assert len(q_vec) == 8


@pytest.mark.unit
def test_retriever_protocol_conformance() -> None:
    fake_retriever = FakeRetriever()
    assert isinstance(fake_retriever, Retriever)

    dense_retriever = DenseRetriever(embedding_model=FakeEmbeddingModel())
    assert isinstance(dense_retriever, Retriever)


@pytest.mark.unit
def test_llm_client_protocol_conformance() -> None:
    fake_llm = FakeLLMClient()
    assert isinstance(fake_llm, LLMClient)

    groq_client = GroqClient(api_key="gsk_dummy_test_key")
    assert isinstance(groq_client, LLMClient)


@pytest.mark.unit
def test_intentional_stubs_raise_not_implemented() -> None:
    """Verify that uncompleted milestone functions raise explicit NotImplementedError."""
    plan = QuestionPlan(
        question_type=QuestionType.LOOKUP,
        sub_questions=["What is X?"],
        reasoning_note="Single lookup.",
    )
    evidence = EvidenceBundle()
    llm = FakeLLMClient()

    # M11 stub
    with pytest.raises(NotImplementedError, match="M11 not implemented yet"):
        synthesize_answer("What is X?", plan, evidence, llm)

    # M12 stub
    with pytest.raises(NotImplementedError, match="M12 not implemented yet"):
        verify_answer("What is X?", plan, DraftAnswer(answer="X is Y."), evidence, llm)

    # M14 stubs
    with pytest.raises(NotImplementedError, match="M14 not implemented yet"):
        supporting_fact_metrics([], [])
    with pytest.raises(NotImplementedError, match="M14 not implemented yet"):
        calculate_efficiency_metrics([])

    # M15 stub
    with pytest.raises(NotImplementedError, match="M15 not implemented yet"):
        run_experiment(AppConfig())

    # M16 stubs
    with pytest.raises(NotImplementedError, match="M16 not implemented yet"):
        paired_bootstrap_ci([1.0], [1.0])
    with pytest.raises(NotImplementedError, match="M16 not implemented yet"):
        mcnemar_test([True], [True])
    with pytest.raises(NotImplementedError, match="M16 not implemented yet"):
        generate_answer_quality_plot({}, "out.png")
    with pytest.raises(NotImplementedError, match="M16 not implemented yet"):
        generate_efficiency_plot({}, "out.png")
    with pytest.raises(NotImplementedError, match="M16 not implemented yet"):
        generate_per_question_outcomes_plot([], "out.png")
    with pytest.raises(NotImplementedError, match="M14/M16 not implemented yet"):
        compare_paired_runs([], [], [])
