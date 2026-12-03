"""Unit tests for configuration loading, overrides, and secret protection."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from rag_benchmark.config import (
    AppConfig,
    load_config,
    scrub_secrets,
    validate_config,
)


@pytest.mark.unit
def test_valid_default_config_loads() -> None:
    config = load_config("configs/default.yaml")
    assert config.experiment.name == "hotpotqa_standard_vs_agentic"
    assert config.experiment.seed == 42
    assert config.experiment.sample_size == 250
    assert config.dataset.name == "hotpotqa"
    assert config.dataset.split == "dev"
    assert config.standard_rag.top_k == 5
    assert config.agentic_rag.top_k == 5
    assert config.agentic_rag.max_rounds == 3
    assert config.agentic_rag.max_sub_questions == 3
    assert config.llm.provider == "ollama"
    assert config.llm.model == "gemma4:12b"
    assert config.llm.base_url == "http://localhost:11434"
    assert config.llm.temperature == 0.0


@pytest.mark.unit
def test_invalid_numeric_settings_raise_actionable_errors() -> None:
    config = load_config("configs/default.yaml")

    # Invalid sample size
    config.experiment.sample_size = -1
    with pytest.raises(ValueError, match="experiment.sample_size must be positive"):
        validate_config(config)

    config.experiment.sample_size = 250
    config.retrieval.batch_size = 0
    with pytest.raises(ValueError, match="retrieval.batch_size must be positive"):
        validate_config(config)

    # Invalid max_rounds
    config.retrieval.batch_size = 32
    config.agentic_rag.max_rounds = 0
    with pytest.raises(ValueError, match="agentic_rag.max_rounds must be at least 1"):
        validate_config(config)

    # Invalid temperature
    config.agentic_rag.max_rounds = 3
    config.llm.temperature = 3.5
    with pytest.raises(ValueError, match="llm.temperature must be between 0.0 and 2.0"):
        validate_config(config)


@pytest.mark.unit
def test_environment_variable_overrides() -> None:
    env_vars = {
        "OLLAMA_MODEL": "gemma4:12b-override",
        "OLLAMA_BASE_URL": "http://localhost:11435",
        "HOTPOTQA_DEV_PATH": "data/custom_hotpot.json",
        "EMBEDDING_CACHE_DIR": "data/custom_cache",
        "RESULTS_DIR": "custom_results",
    }
    with patch.dict(os.environ, env_vars):
        config = load_config("configs/default.yaml")
        assert config.llm.model == "gemma4:12b-override"
        assert config.llm.base_url == "http://localhost:11435"
        assert config.dataset.file_path == "data/custom_hotpot.json"
        assert config.retrieval.cache_dir == "data/custom_cache"
        assert config.experiment.results_dir == "custom_results"


@pytest.mark.unit
def test_secret_scrubbing_helper() -> None:
    secret = "local-test-secret"
    clean_msg = scrub_secrets(f"Failed with {secret} on host", secret)
    assert secret not in clean_msg
    assert "[REDACTED]" in clean_msg
