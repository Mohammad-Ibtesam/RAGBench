"""Interface and contract verification tests (Milestone 0 acceptance)."""

from __future__ import annotations

import pytest

from rag_benchmark.agentic_rag.evidence_checker import check_evidence, retrieve_for_plan
from rag_benchmark.agentic_rag.planner import plan_question
from rag_benchmark.agentic_rag.query_rewriter import rewrite_queries
from rag_benchmark.agentic_rag.synthesizer import synthesize_answer
from rag_benchmark.agentic_rag.verifier import verify_answer
from rag_benchmark.ingestion.hotpotqa import load_hotpotqa, select_sample
from rag_benchmark.ingestion.passages import normalize_context, normalize_passage
from rag_benchmark.llm.base import LLMClient
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.llm.groq_client import GroqClient
from rag_benchmark.retrieval.cache import load_cache, rank_passages, save_cache
from rag_benchmark.retrieval.embeddings import (
    EmbeddingModel,
    FakeEmbeddingModel,
    SentenceTransformerEmbeddingModel,
)
from rag_benchmark.retrieval.retriever import DenseRetriever, FakeRetriever, Retriever
from tests.fixtures.synthetic_examples import (
    create_synthetic_benchmark_example,
    create_synthetic_passage,
    create_synthetic_question_input,
)


@pytest.mark.unit
def test_embedding_model_protocol_conformance() -> None:
    fake_model = FakeEmbeddingModel(dimension=8)
    assert isinstance(fake_model, EmbeddingModel)
    assert fake_model.dimension == 8
    assert fake_model.model_id == "fake-minilm-dim8"

    # Verify method signatures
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
    # M1 stubs
    with pytest.raises(NotImplementedError, match="M1 not implemented yet"):
        select_sample([create_synthetic_benchmark_example()], limit=1)

    # M2 stubs
    with pytest.raises(NotImplementedError, match="M2 not implemented yet"):
        normalize_context("ex1", [])
    with pytest.raises(NotImplementedError, match="M2 not implemented yet"):
        normalize_passage(create_synthetic_passage("ex1", "t", "body"))

    # M3 stubs
    st_model = SentenceTransformerEmbeddingModel()
    with pytest.raises(NotImplementedError, match="M3 not implemented yet"):
        st_model.embed_query("test")

    # M4 stubs
    with pytest.raises(NotImplementedError, match="M4 not implemented yet"):
        rank_passages([0.1], [], [], 1)

    # M5 stubs
    retriever = DenseRetriever(embedding_model=FakeEmbeddingModel())
    with pytest.raises(NotImplementedError, match="M5 not implemented yet"):
        retriever.retrieve(create_synthetic_question_input(), "query")

    # M8 stubs
    with pytest.raises(NotImplementedError, match="M8 not implemented yet"):
        plan_question("What is X?", FakeLLMClient())
