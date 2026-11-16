"""Unit tests for offline fake providers (Retriever, Embedding, LLM)."""

from __future__ import annotations

import json
import pytest

from rag_benchmark.llm.base import LLMResponseFormatError
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.retrieval.embeddings import FakeEmbeddingModel
from rag_benchmark.retrieval.retriever import FakeRetriever
from tests.fixtures.synthetic_examples import create_synthetic_question_input


@pytest.mark.unit
def test_fake_embedding_model_determinism() -> None:
    model = FakeEmbeddingModel(dimension=16)
    vec1 = model.embed_query("Who directed Inception?")
    vec2 = model.embed_query("Who directed Inception?")
    vec3 = model.embed_query("Different query")

    assert vec1 == vec2
    assert vec1 != vec3
    assert len(vec1) == 16


@pytest.mark.unit
def test_fake_retriever_ranks_within_question_pool() -> None:
    retriever = FakeRetriever()
    q_input = create_synthetic_question_input("q_test")

    results = retriever.retrieve(q_input, query="directors", k=2, round_number=1)
    assert len(results) == 2
    assert results[0].rank == 1
    assert results[1].rank == 2
    assert results[0].score >= results[1].score
    assert results[0].passage.example_id == "q_test"
    assert results[1].passage.example_id == "q_test"
    assert len(retriever.call_history) == 1


@pytest.mark.unit
def test_fake_llm_client_canned_responses_and_tokens() -> None:
    llm = FakeLLMClient(
        canned_responses=[
            "First response",
            {"key": "value"},
        ]
    )

    r1 = llm.generate([{"role": "user", "content": "Hello"}])
    assert r1.text == "First response"
    assert r1.prompt_tokens is not None and r1.prompt_tokens > 0
    assert r1.completion_tokens is not None and r1.completion_tokens > 0

    r2 = llm.generate([{"role": "user", "content": "Second"}], response_schema=dict)
    assert json.loads(r2.text) == {"key": "value"}


@pytest.mark.unit
def test_fake_llm_client_schema_validation_error() -> None:
    llm = FakeLLMClient(canned_responses=["NOT VALID JSON"])
    with pytest.raises(LLMResponseFormatError, match="not valid JSON"):
        llm.generate([{"role": "user", "content": "Request schema"}], response_schema=dict)
