"""Unit tests for shared retriever (Milestone 5)."""

from __future__ import annotations

import pytest

from rag_benchmark.retrieval.cache import EmbeddingCache
from rag_benchmark.retrieval.embeddings import FakeEmbeddingModel
from rag_benchmark.retrieval.retriever import DenseRetriever, Retriever, retrieve
from rag_benchmark.schemas import Passage, QuestionInput


def _build_question_input(example_id: str = "ex-1") -> QuestionInput:
    passages = [
        Passage(
            passage_id=f"{example_id}_alpha_0",
            example_id=example_id,
            title="Alpha",
            text="Alpha\nPython programming language guide.",
            sentence_indices=[0],
        ),
        Passage(
            passage_id=f"{example_id}_beta_1",
            example_id=example_id,
            title="Beta",
            text="Beta\nQuantum mechanics and physics.",
            sentence_indices=[0],
        ),
        Passage(
            passage_id=f"{example_id}_gamma_2",
            example_id=example_id,
            title="Gamma",
            text="Gamma\nHistory of ancient Rome.",
            sentence_indices=[0],
        ),
    ]
    return QuestionInput(example_id=example_id, question="What is Alpha?", passages=passages)


@pytest.mark.unit
def test_dense_retriever_returns_ranked_results_with_provenance() -> None:
    model = FakeEmbeddingModel(dimension=8)
    retriever = DenseRetriever(embedding_model=model)
    assert isinstance(retriever, Retriever)

    q_input = _build_question_input()
    query = q_input.passages[1].text  # Exact text match should rank Beta first
    results = retriever.retrieve(q_input, query=query, k=2, round_number=2)

    assert len(results) == 2
    assert results[0].passage.passage_id == "ex-1_beta_1"
    assert results[0].score == pytest.approx(1.0)
    assert [r.rank for r in results] == [1, 2]
    assert all(r.query == query for r in results)
    assert all(r.retrieval_round == 2 for r in results)
    assert all(r.passage.example_id == "ex-1" for r in results)


@pytest.mark.unit
def test_dense_retriever_uses_and_populates_cache() -> None:
    class _CountingFakeModel(FakeEmbeddingModel):
        def __init__(self) -> None:
            super().__init__(dimension=8, model_id="counting-fake")
            self.doc_calls: list[list[str]] = []

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self.doc_calls.append(list(texts))
            return super().embed_documents(texts)

    model = _CountingFakeModel()
    cache = EmbeddingCache(model_id="counting-fake")
    retriever = DenseRetriever(embedding_model=model, cache=cache)
    q_input = _build_question_input()

    # First call embeds all 3 passages and populates cache
    retriever.retrieve(q_input, query="Alpha", k=2, round_number=1)
    assert len(model.doc_calls) == 1
    assert len(model.doc_calls[0]) == 3
    assert len(cache.vectors) == 3

    # Second call hits cache for all passages without calling embed_documents
    retriever.retrieve(q_input, query="Beta", k=2, round_number=2)
    assert len(model.doc_calls) == 1


@pytest.mark.unit
def test_dense_retriever_ignores_cache_on_model_mismatch() -> None:
    model = FakeEmbeddingModel(dimension=8, model_id="new-model")
    stale_cache = EmbeddingCache(model_id="old-model")
    stale_cache.put("ex-1_alpha_0", "ignored", [0.0] * 8)

    retriever = DenseRetriever(embedding_model=model, cache=stale_cache)
    q_input = _build_question_input()
    results = retriever.retrieve(q_input, query=q_input.passages[0].text, k=1)

    assert results[0].passage.passage_id == "ex-1_alpha_0"
    assert results[0].score == pytest.approx(1.0)


@pytest.mark.unit
def test_dense_retriever_handles_empty_passages_and_invalid_args() -> None:
    retriever = DenseRetriever(embedding_model=FakeEmbeddingModel())
    empty_q = QuestionInput(example_id="ex-empty", question="Q?", passages=[])
    assert retriever.retrieve(empty_q, query="Q?", k=5) == []

    q_input = _build_question_input()
    with pytest.raises(ValueError, match="non-empty"):
        retriever.retrieve(q_input, query="   ", k=5)
    with pytest.raises(ValueError, match="positive integer"):
        retriever.retrieve(q_input, query="Alpha", k=0)
    with pytest.raises(ValueError, match="round_number"):
        retriever.retrieve(q_input, query="Alpha", k=2, round_number=0)


@pytest.mark.unit
def test_functional_retrieve_delegates_to_dense_retriever() -> None:
    retriever = DenseRetriever(embedding_model=FakeEmbeddingModel())
    q_input = _build_question_input()
    results = retrieve(q_input, query="Alpha", k=2, round_number=3, retriever=retriever)
    assert len(results) == 2
    assert all(r.retrieval_round == 3 for r in results)

