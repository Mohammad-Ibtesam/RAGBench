"""Unit tests for embedding cache and cosine similarity ranking (Milestone 4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_benchmark.retrieval.cache import (
    EmbeddingCache,
    load_cache,
    rank_passages,
    save_cache,
)
from rag_benchmark.schemas import Passage


def _make_passage(passage_id: str, example_id: str = "ex-1", title: str = "Title") -> Passage:
    return Passage(
        passage_id=passage_id,
        example_id=example_id,
        title=title,
        text=f"{title}\nSome text for {passage_id}.",
        sentence_indices=[0],
    )


@pytest.mark.unit
def test_cache_round_trip_file_and_directory(tmp_path: Path) -> None:
    cache = EmbeddingCache(model_id="fake-model")
    cache.put("p1", "hash1", [1.0, 0.0, 0.0])
    cache.put("p2", "hash2", [0.0, 1.0, 0.0])

    # File path round-trip
    file_path = tmp_path / "my_cache.json"
    save_cache(file_path, cache)
    loaded_from_file = load_cache(file_path)
    assert loaded_from_file.model_id == "fake-model"
    assert loaded_from_file.get("p1", "hash1") == [1.0, 0.0, 0.0]
    assert loaded_from_file.get("p2", "hash2") == [0.0, 1.0, 0.0]
    # Invalidation on changed text_hash
    assert loaded_from_file.get("p1", "different-hash") is None

    # Directory path round-trip
    dir_path = tmp_path / "cache_dir"
    save_cache(dir_path, cache)
    loaded_from_dir = load_cache(dir_path)
    assert loaded_from_dir.model_id == "fake-model"
    assert loaded_from_dir.get("p1", "hash1") == [1.0, 0.0, 0.0]


@pytest.mark.unit
def test_load_cache_missing_and_malformed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cache(tmp_path / "does_not_exist.json")

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_cache(bad_file)


@pytest.mark.unit
def test_rank_passages_cosine_ordering_and_top_k() -> None:
    p1 = _make_passage("p1")
    p2 = _make_passage("p2")
    p3 = _make_passage("p3")
    query = [1.0, 0.0]
    vectors = [
        [0.0, 1.0],   # cosine = 0.0
        [1.0, 0.0],   # cosine = 1.0
        [1.0, 1.0],   # cosine = ~0.7071
    ]

    results = rank_passages(query, [p1, p2, p3], vectors, k=2)
    assert [r.passage.passage_id for r in results] == ["p2", "p3"]
    assert [r.rank for r in results] == [1, 2]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(1.0 / (2.0 ** 0.5))


@pytest.mark.unit
def test_rank_passages_empty_and_zero_vectors() -> None:
    assert rank_passages([1.0, 0.0], [], [], k=5) == []

    p_b = _make_passage("p_b")
    p_a = _make_passage("p_a")
    # Zero passage vector + zero query vector should not produce NaN
    res_zero_q = rank_passages([0.0, 0.0], [p_b, p_a], [[1.0, 0.0], [0.0, 1.0]], k=2)
    assert [r.passage.passage_id for r in res_zero_q] == ["p_a", "p_b"]
    assert all(r.score == 0.0 for r in res_zero_q)

    res_zero_p = rank_passages([1.0, 0.0], [p_b, p_a], [[0.0, 0.0], [1.0, 0.0]], k=2)
    assert [r.passage.passage_id for r in res_zero_p] == ["p_a", "p_b"]
    assert res_zero_p[0].score == pytest.approx(1.0)
    assert res_zero_p[1].score == 0.0


@pytest.mark.unit
def test_rank_passages_stable_tie_breaking() -> None:
    passages = [_make_passage("p_c"), _make_passage("p_a"), _make_passage("p_b")]
    vectors = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    results = rank_passages([1.0, 0.0], passages, vectors, k=3)
    assert [r.passage.passage_id for r in results] == ["p_a", "p_b", "p_c"]


@pytest.mark.unit
def test_rank_passages_rejects_mismatches_and_cross_example_leakage() -> None:
    p1 = _make_passage("p1", example_id="ex-1")
    p2 = _make_passage("p2", example_id="ex-2")

    with pytest.raises(ValueError, match="Cross-example"):
        rank_passages([1.0, 0.0], [p1, p2], [[1.0, 0.0], [0.0, 1.0]], k=2)

    with pytest.raises(ValueError, match="Dimension mismatch"):
        rank_passages([1.0, 0.0], [p1], [[1.0, 0.0, 0.0]], k=1)

    with pytest.raises(ValueError, match="does not match"):
        rank_passages([1.0, 0.0], [p1], [], k=1)

    with pytest.raises(ValueError, match="positive integer"):
        rank_passages([1.0, 0.0], [p1], [[1.0, 0.0]], k=0)

