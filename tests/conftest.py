"""Pytest configuration and shared fixtures for offline test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_benchmark.config import AppConfig, load_config
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.retrieval.embeddings import FakeEmbeddingModel
from rag_benchmark.retrieval.retriever import FakeRetriever
from rag_benchmark.schemas import BenchmarkExample, QuestionInput
from tests.fixtures.synthetic_examples import (
    create_synthetic_benchmark_example,
    create_synthetic_question_input,
)


@pytest.fixture
def synthetic_example() -> BenchmarkExample:
    return create_synthetic_benchmark_example()


@pytest.fixture
def synthetic_question_input() -> QuestionInput:
    return create_synthetic_question_input()


@pytest.fixture
def fake_retriever() -> FakeRetriever:
    return FakeRetriever(default_score=0.95)


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient(
        canned_responses=["yes, they were both American filmmakers [Passage: example_001_scott_derrickson_0]"]
    )


@pytest.fixture
def fake_embedding_model() -> FakeEmbeddingModel:
    return FakeEmbeddingModel(dimension=8)


@pytest.fixture
def app_config() -> AppConfig:
    return load_config("configs/default.yaml")


@pytest.fixture
def tiny_fixture_path() -> Path:
    return Path(__file__).parent / "fixtures" / "hotpotqa_tiny.json"
