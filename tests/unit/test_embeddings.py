"""Unit tests for embedding model adapters (Milestone 3)."""

from __future__ import annotations

import math

import pytest

from rag_benchmark.retrieval.embeddings import (
    EmbeddingModel,
    FakeEmbeddingModel,
    SentenceTransformerEmbeddingModel,
)


@pytest.mark.unit
def test_fake_embedding_model_implements_protocol_and_is_deterministic() -> None:
    model = FakeEmbeddingModel(dimension=8, model_id="fake-dim8")
    assert isinstance(model, EmbeddingModel)
    assert model.dimension == 8
    assert model.model_id == "fake-dim8"

    docs1 = model.embed_documents(["hello world", "second text"])
    docs2 = model.embed_documents(["hello world", "second text"])
    query = model.embed_query("hello world")

    assert len(docs1) == 2
    assert len(docs1[0]) == 8
    assert docs1 == docs2
    assert query == docs1[0]
    assert all(math.isfinite(x) for vec in docs1 for x in vec)


@pytest.mark.unit
def test_fake_embedding_model_handles_empty_input() -> None:
    model = FakeEmbeddingModel()
    assert model.embed_documents([]) == []


@pytest.mark.unit
def test_sentence_transformer_embedding_model_empty_input_does_not_load() -> None:
    model = SentenceTransformerEmbeddingModel()
    assert model.dimension == 384
    assert model.model_id == "sentence-transformers/all-MiniLM-L6-v2"
    assert model.embed_documents([]) == []
    assert model._model is None


@pytest.mark.unit
def test_sentence_transformer_embedding_model_batches_and_validates() -> None:
    class _StubBackend:
        def __init__(self) -> None:
            self.batches: list[list[str]] = []

        def encode(self, texts: list[str], normalize_embeddings: bool = True):
            assert normalize_embeddings is True
            self.batches.append(list(texts))
            return [[0.1] * 384 for _ in texts]

    model = SentenceTransformerEmbeddingModel(batch_size=2)
    stub = _StubBackend()
    model._model = stub

    docs = model.embed_documents(["a", "b", "c"])
    assert len(docs) == 3
    assert all(len(v) == 384 for v in docs)
    assert stub.batches == [["a", "b"], ["c"]]

    q = model.embed_query("query")
    assert len(q) == 384


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_vec, match",
    [
        ([0.1] * 10, "dimension"),
        ([float("nan")] + [0.0] * 383, "non-finite"),
        ([float("inf")] + [0.0] * 383, "non-finite"),
    ],
)
def test_sentence_transformer_rejects_invalid_vectors(bad_vec: list[float], match: str) -> None:
    class _BadBackend:
        def encode(self, texts: list[str], normalize_embeddings: bool = True):
            return [bad_vec for _ in texts]

    model = SentenceTransformerEmbeddingModel()
    model._model = _BadBackend()

    with pytest.raises(ValueError, match=match):
        model.embed_documents(["test"])

    with pytest.raises(ValueError, match=match):
        model.embed_query("test")

