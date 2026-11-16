"""Embedding models and interfaces (Milestone 3 Contract).

Authoritative contract: AGENTS.md Section 6 (M3).
Defines the EmbeddingModel protocol, SentenceTransformers wrapper stub,
and a deterministic FakeEmbeddingModel for offline testing.
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol, runtime_checkable


@runtime_checkable
class EmbeddingModel(Protocol):
    """Protocol for document and query text embedding providers."""

    @property
    def dimension(self) -> int:
        """Dimensionality of the output embedding vectors."""
        ...

    @property
    def model_id(self) -> str:
        """Identifier of the underlying embedding model."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Compute embedding vectors for a list of document/passage texts.

        Args:
            texts: List of strings to embed.

        Returns:
            List of float vectors, each of length self.dimension.
        """
        ...

    def embed_query(self, text: str) -> list[float]:
        """Compute embedding vector for a single query text.

        Args:
            text: Query string to embed.

        Returns:
            Float vector of length self.dimension.
        """
        ...


class SentenceTransformerEmbeddingModel:
    """CPU sentence-transformers wrapper for 'sentence-transformers/all-MiniLM-L6-v2'.

    Loads lazily to preserve memory on 16GB RAM machines.
    """

    def __init__(
        self,
        model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._batch_size = batch_size
        self._model = None

    @property
    def dimension(self) -> int:
        return 384

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError(
            "M3 not implemented yet: SentenceTransformerEmbeddingModel will embed documents."
        )

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError(
            "M3 not implemented yet: SentenceTransformerEmbeddingModel will embed queries."
        )


class FakeEmbeddingModel:
    """Deterministic fake embedding model for offline unit and contract testing.

    Generates pseudo-random but deterministic unit vectors based on text hashing.
    Requires no PyTorch or external model downloads.
    """

    def __init__(self, dimension: int = 8, model_id: str = "fake-minilm-dim8") -> None:
        self._dimension = dimension
        self._model_id = model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_id(self) -> str:
        return self._model_id

    def _hash_to_vector(self, text: str) -> list[float]:
        vec = []
        for i in range(self._dimension):
            h = hashlib.sha256(f"{text}_{i}".encode("utf-8")).hexdigest()
            val = (int(h[:8], 16) / 0xFFFFFFFF) * 2.0 - 1.0
            vec.append(val)
        # Normalize to unit length
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_to_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._hash_to_vector(text)
