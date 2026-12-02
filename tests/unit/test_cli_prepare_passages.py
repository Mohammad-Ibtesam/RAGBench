"""Tests for preparing passage embeddings from the CLI."""

from __future__ import annotations

from pathlib import Path

import pytest

import rag_benchmark.cli as cli
from rag_benchmark.config import AppConfig
from rag_benchmark.retrieval.cache import load_cache
from rag_benchmark.retrieval.embeddings import FakeEmbeddingModel
from tests.fixtures.synthetic_examples import create_synthetic_benchmark_example


@pytest.mark.unit
def test_prepare_passages_embeds_selected_sample_and_reuses_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = AppConfig()
    config.dataset.file_path = "fixture.json"
    config.retrieval.cache_dir = str(tmp_path / "cache")
    config.retrieval.embedding_model_id = "fake-minilm-dim8"
    examples = [
        create_synthetic_benchmark_example("e1"),
        create_synthetic_benchmark_example("e2"),
    ]
    monkeypatch.setattr(cli, "load_config", lambda _path: config)

    from rag_benchmark.ingestion import hotpotqa
    from rag_benchmark.retrieval import embeddings

    monkeypatch.setattr(hotpotqa, "load_hotpotqa", lambda _path, split: examples)
    calls: list[int] = []

    class CountingEmbeddingModel:
        def __init__(self, *, model_id: str, device: str, batch_size: int) -> None:
            assert model_id == "fake-minilm-dim8"
            assert device == "cpu"
            assert batch_size == 32
            self.model = FakeEmbeddingModel(model_id=model_id)

        @property
        def model_id(self) -> str:
            return self.model.model_id

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            calls.append(len(texts))
            return self.model.embed_documents(texts)

    monkeypatch.setattr(
        embeddings, "SentenceTransformerEmbeddingModel", CountingEmbeddingModel
    )
    arguments = [
        "--config",
        "unused.yaml",
        "prepare-passages",
        "--dataset",
        "hotpotqa",
        "--split",
        "dev",
        "--limit",
        "2",
        "--seed",
        "42",
    ]

    assert cli.main(arguments) == 0
    output = capsys.readouterr().out
    assert "Examples: 2 (seed=42)" in output
    assert "Unique passages: 6" in output
    assert "Newly embedded: 6" in output
    cache_path = tmp_path / "cache" / "embedding_cache.json"
    cache = load_cache(cache_path)
    assert cache.model_id == "fake-minilm-dim8"
    assert len(cache.vectors) == 6
    assert calls == [6]

    assert cli.main(arguments) == 0
    assert "Newly embedded: 0" in capsys.readouterr().out
    assert calls == [6]


@pytest.mark.unit
def test_prepare_passages_reports_unsupported_dataset(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "load_config", lambda _path: AppConfig())

    exit_code = cli.main(
        ["prepare-passages", "--dataset", "other", "--limit", "1"]
    )

    assert exit_code == 1
    assert "supports HotpotQA" in capsys.readouterr().err


@pytest.mark.unit
def test_prepare_passages_rejects_insufficient_dataset_examples(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = AppConfig()
    monkeypatch.setattr(cli, "load_config", lambda _path: config)

    from rag_benchmark.ingestion import hotpotqa

    monkeypatch.setattr(
        hotpotqa,
        "load_hotpotqa",
        lambda _path, split: [create_synthetic_benchmark_example("only-one")],
    )

    exit_code = cli.main(
        ["prepare-passages", "--dataset", "hotpotqa", "--limit", "2"]
    )

    assert exit_code == 1
    assert "only 1 are available" in capsys.readouterr().err
