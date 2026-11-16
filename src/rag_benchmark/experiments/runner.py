"""Experiment runner: paired benchmarking and execution coordination (Milestone 15 Contract).

Authoritative contract: AGENTS.md Section 6 (M15) and Section 7.
Coordinates running Standard RAG and Agentic RAG over the exact same selected
HotpotQA examples, persisting JSONL traces, CSV summaries, and manifests.
"""

from __future__ import annotations

from rag_benchmark.config import AppConfig
from rag_benchmark.schemas import (
    BenchmarkExample,
    ExperimentSummary,
)


def run_experiment(
    config: AppConfig,
    systems: list[str] | None = None,
    examples: list[BenchmarkExample] | None = None,
) -> ExperimentSummary:
    """Run benchmark evaluation across specified systems and examples.

    Args:
        config: Validated AppConfig.
        systems: List of systems to evaluate (e.g. ['standard', 'agentic']).
        examples: Optional pre-loaded BenchmarkExamples. If None, loaded via config.

    Returns:
        ExperimentSummary detailing metrics, outputs, and artifact paths.

    Raises:
        NotImplementedError: Stubbed until Milestone 15 implementation.
    """
    raise NotImplementedError(
        "M15 not implemented yet: run_experiment will coordinate paired runs and persistence."
    )
