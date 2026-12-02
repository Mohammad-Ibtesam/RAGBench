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
    assert config.llm.model == "openai/gpt-oss-120b"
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
        "GROQ_API_KEY": "gsk_test_override_key_999",
        "GROQ_MODEL": "openai/gpt-oss-120b-override",
        "HOTPOTQA_DEV_PATH": "data/custom_hotpot.json",
        "EMBEDDING_CACHE_DIR": "data/custom_cache",
        "RESULTS_DIR": "custom_results",
    }
    with patch.dict(os.environ, env_vars):
        config = load_config("configs/default.yaml")
        assert config.llm.api_key == "gsk_test_override_key_999"
        assert config.llm.model == "openai/gpt-oss-120b-override"
        assert config.dataset.file_path == "data/custom_hotpot.json"
        assert config.retrieval.cache_dir == "data/custom_cache"
        assert config.experiment.results_dir == "custom_results"


@pytest.mark.unit
def test_secret_scrubbing_and_repr_protection() -> None:
    secret_key = "gsk_super_secret_token_12345"
    with patch.dict(os.environ, {"GROQ_API_KEY": secret_key}):
        config = load_config("configs/default.yaml")
        # Repr of LLMConfig and AppConfig must mask secret
        repr_str = repr(config)
        assert secret_key not in repr_str
        assert "***" in repr_str

        # scrub_secrets helper
        err_msg = f"Failed with {secret_key} on host"
        clean_msg = scrub_secrets(err_msg, secret_key)
        assert secret_key not in clean_msg
        assert "[REDACTED]" in clean_msg
