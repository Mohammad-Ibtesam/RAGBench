"""Shared passage retriever interface and implementations (Milestone 5 Contract).

Authoritative contract: AGENTS.md Section 6 (M5).
Provides the common retrieval interface used by both Standard RAG and Agentic RAG,
ensuring strict restriction to the current question's candidate passage pool.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


from rag_benchmark.retrieval.cache import EmbeddingCache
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
        raise NotImplementedError(
            "M5 not implemented yet: DenseRetriever will embed query and rank passages."
        )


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
