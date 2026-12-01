"""Shared passage retriever interface and implementations (Milestone 5 Contract).

Authoritative contract: AGENTS.md Section 6 (M5).
Provides the common retrieval interface used by both Standard RAG and Agentic RAG,
ensuring strict restriction to the current question's candidate passage pool.
"""

from __future__ import annotations

import hashlib
from typing import Any, Protocol, runtime_checkable

from rag_benchmark.retrieval.cache import EmbeddingCache, rank_passages
from rag_benchmark.retrieval.embeddings import EmbeddingModel
from rag_benchmark.schemas import QuestionInput, RetrievalResult


@runtime_checkable
class Retriever(Protocol):
    """Protocol for question-isolated passage retrievers."""

    def retrieve(
        self,
        question_input: QuestionInput,
        query: str,
        k: int = 5,
        round_number: int = 1,
    ) -> list[RetrievalResult]:
        """Retrieve the top-k passages for a query from question_input.passages.

        Args:
            question_input: Runtime container containing only this question's candidate passages.
            query: Search query text.
            k: Number of passages to return.
            round_number: Retrieval round provenance counter.

        Returns:
            Ranked list of RetrievalResult objects.
        """
        ...


class DenseRetriever:
    """Production retriever using EmbeddingModel and EmbeddingCache."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        cache: EmbeddingCache | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.cache = cache

    def retrieve(
        self,
        question_input: QuestionInput,
        query: str,
        k: int = 5,
        round_number: int = 1,
    ) -> list[RetrievalResult]:
        """Retrieve top-k passages from question_input.passages using dense cosine similarity."""
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k!r}.")
        if isinstance(round_number, bool) or not isinstance(round_number, int) or round_number < 1:
            raise ValueError(f"round_number must be >= 1, got {round_number!r}.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        passages = question_input.passages
        if not passages:
            return []

        for passage in passages:
            if passage.example_id != question_input.example_id:
                raise ValueError(
                    f"Passage leakage detected: {passage.passage_id} belongs to "
                    f"{passage.example_id!r}, expected {question_input.example_id!r}."
                )

        use_cache = (
            self.cache is not None
            and self.cache.model_id == self.embedding_model.model_id
        )

        passage_vectors: list[list[float] | None] = [None] * len(passages)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        missing_hashes: list[str] = []

        for idx, passage in enumerate(passages):
            text_hash = hashlib.sha256(passage.text.encode("utf-8")).hexdigest()
            cached = self.cache.get(passage.passage_id, text_hash) if use_cache else None
            if cached is not None:
                passage_vectors[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(passage.text)
                missing_hashes.append(text_hash)

        if missing_texts:
            computed = self.embedding_model.embed_documents(missing_texts)
            if len(computed) != len(missing_texts):
                raise ValueError(
                    f"EmbeddingModel returned {len(computed)} vectors for "
                    f"{len(missing_texts)} passages."
                )
            for idx, text_hash, vec in zip(missing_indices, missing_hashes, computed):
                passage_vectors[idx] = vec
                if use_cache and self.cache is not None:
                    self.cache.put(passages[idx].passage_id, text_hash, vec)

        resolved_vectors = [vec for vec in passage_vectors if vec is not None]
        query_vector = self.embedding_model.embed_query(query)
        ranked = rank_passages(
            query_vector=query_vector,
            passages=passages,
            passage_vectors=resolved_vectors,
            k=k,
        )
        return [
            RetrievalResult(
                passage=result.passage,
                score=result.score,
                rank=result.rank,
                query=query,
                retrieval_round=round_number,
            )
            for result in ranked
        ]


class FakeRetriever:
    """In-memory fake retriever for testing pipelines offline without real embeddings.

    Returns the first k candidate passages from question_input with mock cosine scores.
    """

    def __init__(self, default_score: float = 0.9) -> None:
        self.default_score = default_score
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
        selected = question_input.passages[:k]
        results = []
        for rank, p in enumerate(selected, start=1):
            # Deterministic descending score
            score = max(0.0, self.default_score - (rank - 1) * 0.1)
            results.append(
                RetrievalResult(
                    passage=p,
                    score=score,
                    rank=rank,
                    query=query,
                    retrieval_round=round_number,
                )
            )
        return results


def retrieve(
    question_input: QuestionInput,
    query: str,
    k: int = 5,
    round_number: int = 1,
    retriever: Retriever | None = None,
) -> list[RetrievalResult]:
    """Convenience functional interface to execute retrieval on question candidate pool.

    Args:
        question_input: Question runtime input.
        query: Query string.
        k: Maximum passages.
        round_number: Round index.
        retriever: Optional injected Retriever instance.

    Returns:
        List of RetrievalResult objects.
    """
    if retriever is None:
        raise NotImplementedError(
            "Default retriever initialization not implemented yet. Provide an explicit Retriever."
        )
    return retriever.retrieve(
        question_input=question_input,
        query=query,
        k=k,
        round_number=round_number,
    )
