"""Configuration loading and validation for RAGBench.

Handles loading settings from YAML files, applying environment variable
overrides, validating numeric ranges and parameters, and scrubbing sensitive
tokens (such as API keys) from logs and error messages.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    name: str = "hotpotqa_standard_vs_agentic"
    seed: int = 42
    sample_size: int = 250
    results_dir: str = "results"


@dataclass
class DatasetConfig:
    name: str = "hotpotqa"
    split: str = "dev"
    file_path: str = "data/raw/hotpot_dev_distractor_v1.json"
    sample_limit: int = 250
    sample_seed: int = 42


@dataclass
class RetrievalConfig:
    embedding_model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    cache_dir: str = "data/cache"
    similarity_metric: str = "cosine"
    batch_size: int = 32
    device: str = "cpu"


@dataclass
class LLMConfig:
    provider: str = "groq"
    model: str = "openai/gpt-oss-120b"
    api_key: str | None = None
    temperature: float = 0.0
    max_retries: int = 3
    timeout_seconds: float = 60.0

    def __repr__(self) -> str:
        # Prevent secret leakage in representations and logs
        masked_key = "***" if self.api_key else None
        return (
            f"LLMConfig(provider={self.provider!r}, model={self.model!r}, "
            f"api_key={masked_key!r}, temperature={self.temperature}, "
            f"max_retries={self.max_retries}, timeout_seconds={self.timeout_seconds})"
        )


@dataclass
class StandardRAGConfig:
    top_k: int = 5
    max_retrieval_calls: int = 1
    max_generation_calls: int = 1


@dataclass
class AgenticRAGConfig:
    top_k: int = 5
    max_rounds: int = 3
    max_sub_questions: int = 3
    max_llm_calls: int = 10


@dataclass
class EvaluationConfig:
    metrics: list[str] = field(
        default_factory=lambda: ["exact_match", "f1", "supporting_fact_f1"]
    )
    bootstrap_iterations: int = 1000
    bootstrap_seed: int = 42
    significance_level: float = 0.05


@dataclass
class AppConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    standard_rag: StandardRAGConfig = field(default_factory=StandardRAGConfig)
    agentic_rag: AgenticRAGConfig = field(default_factory=AgenticRAGConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __repr__(self) -> str:
        return (
            f"AppConfig(experiment={self.experiment!r}, dataset={self.dataset!r}, "
            f"retrieval={self.retrieval!r}, llm={self.llm!r}, "
            f"standard_rag={self.standard_rag!r}, agentic_rag={self.agentic_rag!r}, "
            f"evaluation={self.evaluation!r})"
        )


def scrub_secrets(text: str, secret: str | None) -> str:
    """Ensure secret values never appear in logs or error messages."""
    if not secret or not text:
        return text
    return text.replace(secret, "[REDACTED]")


def validate_config(config: AppConfig) -> None:
    """Validate all numeric ranges and mandatory constraints on AppConfig.

    Raises:
        ValueError: If any configuration value is invalid.
    """
    if config.experiment.sample_size <= 0:
        raise ValueError(
            f"experiment.sample_size must be positive, got {config.experiment.sample_size}"
        )
    if config.dataset.sample_limit <= 0:
        raise ValueError(
            f"dataset.sample_limit must be positive, got {config.dataset.sample_limit}"
        )
    if config.retrieval.batch_size <= 0:
        raise ValueError(
            f"retrieval.batch_size must be positive, got {config.retrieval.batch_size}"
        )
    if config.standard_rag.top_k <= 0:
        raise ValueError(
            f"standard_rag.top_k must be positive, got {config.standard_rag.top_k}"
        )
    if config.agentic_rag.top_k <= 0:
        raise ValueError(
            f"agentic_rag.top_k must be positive, got {config.agentic_rag.top_k}"
        )
    if config.agentic_rag.max_rounds <= 0:
        raise ValueError(
            f"agentic_rag.max_rounds must be at least 1, got {config.agentic_rag.max_rounds}"
        )
    if config.agentic_rag.max_sub_questions <= 0:
        raise ValueError(
            f"agentic_rag.max_sub_questions must be at least 1, got {config.agentic_rag.max_sub_questions}"
        )
    if config.llm.temperature < 0.0 or config.llm.temperature > 2.0:
        raise ValueError(
            f"llm.temperature must be between 0.0 and 2.0, got {config.llm.temperature}"
        )
    if config.llm.timeout_seconds <= 0:
        raise ValueError(
            f"llm.timeout_seconds must be positive, got {config.llm.timeout_seconds}"
        )
    if config.evaluation.bootstrap_iterations <= 0:
        raise ValueError(
            f"evaluation.bootstrap_iterations must be positive, got {config.evaluation.bootstrap_iterations}"
        )


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from a YAML file, apply environment overrides, and validate.

    Args:
        path: Optional path to YAML configuration file. Defaults to configs/default.yaml.

    Returns:
        Validated AppConfig instance.
    """
    raw_data: dict[str, Any] = {}
    config_path = Path(path) if path else Path("configs/default.yaml")

    if config_path.is_file():
        with open(config_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
            if isinstance(loaded, dict):
                raw_data = loaded

    # Build typed sub-configs from dictionary
    exp_data = raw_data.get("experiment", {})
    experiment = ExperimentConfig(
        name=exp_data.get("name", "hotpotqa_standard_vs_agentic"),
        seed=exp_data.get("seed", 42),
        sample_size=exp_data.get("sample_size", 250),
        results_dir=exp_data.get("results_dir", "results"),
    )

    ds_data = raw_data.get("dataset", {})
    dataset = DatasetConfig(
        name=ds_data.get("name", "hotpotqa"),
        split=ds_data.get("split", "dev"),
        file_path=ds_data.get("file_path", "data/raw/hotpot_dev_distractor_v1.json"),
        sample_limit=ds_data.get("sample_limit", 250),
        sample_seed=ds_data.get("sample_seed", 42),
    )

    ret_data = raw_data.get("retrieval", {})
    retrieval = RetrievalConfig(
        embedding_model_id=ret_data.get(
            "embedding_model_id", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        cache_dir=ret_data.get("cache_dir", "data/cache"),
        similarity_metric=ret_data.get("similarity_metric", "cosine"),
        batch_size=ret_data.get("batch_size", 32),
        device=ret_data.get("device", "cpu"),
    )

    llm_data = raw_data.get("llm", {})
    llm = LLMConfig(
        provider=llm_data.get("provider", "groq"),
        model=llm_data.get("model", "openai/gpt-oss-120b"),
        api_key=llm_data.get("api_key"),
        temperature=float(llm_data.get("temperature", 0.0)),
        max_retries=int(llm_data.get("max_retries", 3)),
        timeout_seconds=float(llm_data.get("timeout_seconds", 60.0)),
    )

    std_data = raw_data.get("standard_rag", {})
    standard_rag = StandardRAGConfig(
        top_k=int(std_data.get("top_k", 5)),
        max_retrieval_calls=int(std_data.get("max_retrieval_calls", 1)),
        max_generation_calls=int(std_data.get("max_generation_calls", 1)),
    )

    agent_data = raw_data.get("agentic_rag", {})
    agentic_rag = AgenticRAGConfig(
        top_k=int(agent_data.get("top_k", 5)),
        max_rounds=int(agent_data.get("max_rounds", 3)),
        max_sub_questions=int(agent_data.get("max_sub_questions", 3)),
        max_llm_calls=int(agent_data.get("max_llm_calls", 10)),
    )

    eval_data = raw_data.get("evaluation", {})
    evaluation = EvaluationConfig(
        metrics=eval_data.get(
            "metrics", ["exact_match", "f1", "supporting_fact_f1"]
        ),
        bootstrap_iterations=int(eval_data.get("bootstrap_iterations", 1000)),
        bootstrap_seed=int(eval_data.get("bootstrap_seed", 42)),
        significance_level=float(eval_data.get("significance_level", 0.05)),
    )

    # Apply environment variable overrides
    if "GROQ_API_KEY" in os.environ:
        llm.api_key = os.environ["GROQ_API_KEY"]
    if "GROQ_MODEL" in os.environ:
        llm.model = os.environ["GRO_MODEL"] if "GRO_MODEL" in os.environ else os.environ["GROQ_MODEL"]
    if "HOTPOTQA_DEV_PATH" in os.environ:
        dataset.file_path = os.environ["HOTPOTQA_DEV_PATH"]
    if "EMBEDDING_CACHE_DIR" in os.environ:
        retrieval.cache_dir = os.environ["EMBEDDING_CACHE_DIR"]
    if "RESULTS_DIR" in os.environ:
        experiment.results_dir = os.environ["RESULTS_DIR"]

    app_config = AppConfig(
        experiment=experiment,
        dataset=dataset,
        retrieval=retrieval,
        llm=llm,
        standard_rag=standard_rag,
        agentic_rag=agentic_rag,
        evaluation=evaluation,
    )

    validate_config(app_config)
    return app_config
