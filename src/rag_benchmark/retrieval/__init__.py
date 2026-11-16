"""Retrieval, embeddings, caching, and similarity search."""

from rag_benchmark.retrieval.cache import (
    EmbeddingCache,
    load_cache,
    rank_passages,
    save_cache,
)
from rag_benchmark.retrieval.embeddings import (
    EmbeddingModel,
    FakeEmbeddingModel,
    SentenceTransformerEmbeddingModel,
)
from rag_benchmark.retrieval.retriever import (
    DenseRetriever,
    FakeRetriever,
    Retriever,
    retrieve,
)

__all__ = [
    "EmbeddingModel",
    "FakeEmbeddingModel",
    "SentenceTransformerEmbeddingModel",
    "EmbeddingCache",
    "load_cache",
    "save_cache",
    "rank_passages",
    "Retriever",
    "DenseRetriever",
    "FakeRetriever",
    "retrieve",
]
