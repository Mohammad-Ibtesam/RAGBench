"""Interface and contract verification tests."""

from __future__ import annotations

import pytest

from rag_benchmark.llm.base import LLMClient
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.llm.groq_client import GroqClient
from rag_benchmark.retrieval.embeddings import EmbeddingModel, FakeEmbeddingModel
from rag_benchmark.retrieval.retriever import DenseRetriever, FakeRetriever, Retriever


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
