"""Embedding cache and vector cosine ranking (Milestone 4 Contract).

Authoritative contract: AGENTS.md Section 6 (M4).
Manages disk caching of passage embeddings keyed by (passage_id, text_hash, model_id),
and provides pure cosine similarity ranking with safe tie-breaking and zero-vector handling.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rag_benchmark.schemas import Passage, RetrievalResult


@dataclass
class EmbeddingCache:
    """In-memory and on-disk cache for precomputed passage vectors."""

    model_id: str
    vectors: dict[str, list[float]] = field(default_factory=dict)
    text_hashes: dict[str, str] = field(default_factory=dict)

    def get(self, passage_id: str, text_hash: str) -> list[float] | None:
        """Retrieve cached vector if present and text hash matches."""
        if passage_id in self.vectors and self.text_hashes.get(passage_id) == text_hash:
            return self.vectors[passage_id]
        return None

    def put(self, passage_id: str, text_hash: str, vector: list[float]) -> None:
        """Store computed vector with associated text hash."""
        self.vectors[passage_id] = vector
        self.text_hashes[passage_id] = text_hash


def _resolve_cache_file(path: Path | str) -> Path:
    resolved = Path(path)
    if resolved.exists() and resolved.is_dir():
        return resolved / "embedding_cache.json"
    if not resolved.suffix:
        return resolved / "embedding_cache.json"
    return resolved


def load_cache(path: Path | str) -> EmbeddingCache:
    """Load cached embedding vectors from disk.

    Args:
        path: Directory or file path for the cache.

    Returns:
        Loaded EmbeddingCache instance.

    Raises:
        FileNotFoundError: If the cache file does not exist.
        ValueError: If the cache file is malformed or contains invalid data.
    """
    cache_file = _resolve_cache_file(path)
    if not cache_file.exists():
        raise FileNotFoundError(f"Embedding cache file not found: {cache_file}")

    try:
        payload: Any = json.loads(cache_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in embedding cache ({cache_file}): {exc.msg}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Embedding cache must be a JSON object, got {type(payload).__name__}.")

    model_id = payload.get("model_id")
    vectors = payload.get("vectors")
    text_hashes = payload.get("text_hashes")

    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Embedding cache missing valid 'model_id' string.")
    if not isinstance(vectors, dict) or not isinstance(text_hashes, dict):
        raise ValueError("Embedding cache must contain 'vectors' and 'text_hashes' objects.")

    parsed_vectors: dict[str, list[float]] = {}
    for passage_id, vec in vectors.items():
        if not isinstance(passage_id, str) or not isinstance(vec, list):
            raise ValueError(f"Invalid vector entry for passage_id {passage_id!r}.")
        parsed_vectors[passage_id] = [float(x) for x in vec]

    parsed_hashes: dict[str, str] = {}
    for passage_id, h in text_hashes.items():
        if not isinstance(passage_id, str) or not isinstance(h, str):
            raise ValueError(f"Invalid text_hash entry for passage_id {passage_id!r}.")
        parsed_hashes[passage_id] = h

    return EmbeddingCache(
        model_id=model_id,
        vectors=parsed_vectors,
        text_hashes=parsed_hashes,
    )


def save_cache(path: Path | str, cache: EmbeddingCache) -> None: 
    """Persist cached embedding vectors to disk.

    Args:
        path: Directory or file path for the cache.
        cache: EmbeddingCache instance to persist.

    Raises:
        NotImplementedError: Stubbed until Milestone 4 implementation.
    """
    cache_file = _resolve_cache_file(path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_id": cache.model_id,
        "vectors": cache.vectors,
        "text_hashes": cache.text_hashes,
    }
    cache_file.write_text(json.dumps(payload), encoding="utf-8")


def rank_passages(
    query_vector: list[float],
    passages: list[Passage],
    passage_vectors: list[list[float]],
    k: int,
) -> list[RetrievalResult]:
    """Rank passages against a query vector using cosine similarity.

    Requires:
        - len(passages) == len(passage_vectors)
        - k > 0
        - Higher cosine similarity ranks first.
        - Deterministic tie-breaking on passage_id.
        - Robust handling of zero/degenerate vectors.

    Args:
        query_vector: Query embedding vector.
        passages: Candidate passages for the specific question.
        passage_vectors: Corresponding vectors for each candidate passage.
        k: Maximum number of top passages to return.

    Returns:
        List of RetrievalResult objects ranked by descending score.

    Raises:
        NotImplementedError: Stubbed until Milestone 4 implementation.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    if len(passages) != len(passage_vectors):
        raise ValueError(
            f"Passages count ({len(passages)}) does not match "
            f"passage_vectors count ({len(passage_vectors)})."
        )
    if not passages:
        return []

    example_ids = {p.example_id for p in passages}
    if len(example_ids) > 1:
        raise ValueError(
            f"Cross-example passages detected in rank_passages: {sorted(example_ids)}."
        )

    dim = len(query_vector)
    if dim == 0:
        raise ValueError("query_vector cannot be empty.")
    for idx, vec in enumerate(passage_vectors):
        if len(vec) != dim:
            raise ValueError(
                f"Dimension mismatch at passage index {idx}: "
                f"expected {dim}, got {len(vec)}."
            )

    q = np.asarray(query_vector, dtype=np.float64)
    p_mat = np.asarray(passage_vectors, dtype=np.float64)

    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(p_mat)):
        raise ValueError("Vectors must contain only finite numeric values.")

    q_norm = float(np.linalg.norm(q))
    p_norms = np.linalg.norm(p_mat, axis=1)

    if q_norm == 0.0:
        scores = np.zeros(len(passages), dtype=np.float64)
    else:
        dots = p_mat @ q
        denom = p_norms * q_norm
        scores = np.where(p_norms > 0.0, dots / np.where(denom > 0.0, denom, 1.0), 0.0)

    ranked_indices = sorted(
        range(len(passages)),
        key=lambda idx: (-float(scores[idx]), passages[idx].passage_id),
    )

    top_k = ranked_indices[:k]
    return [
        RetrievalResult(
            passage=passages[idx],
            score=float(scores[idx]),
            rank=rank,
            query="",
            retrieval_round=1,
        )
        for rank, idx in enumerate(top_k, start=1)
    ]
