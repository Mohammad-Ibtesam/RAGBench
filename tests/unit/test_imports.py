"""Unit tests verifying all planned modules and subpackages import without errors."""

from __future__ import annotations

import importlib
import pytest


MODULE_PATHS = [
    "rag_benchmark",
    "rag_benchmark.schemas",
    "rag_benchmark.config",
    "rag_benchmark.ingestion",
    "rag_benchmark.ingestion.hotpotqa",
    "rag_benchmark.ingestion.passages",
    "rag_benchmark.retrieval",
    "rag_benchmark.retrieval.embeddings",
    "rag_benchmark.retrieval.cache",
    "rag_benchmark.retrieval.retriever",
    "rag_benchmark.llm",
    "rag_benchmark.llm.base",
    "rag_benchmark.llm.fake",
    "rag_benchmark.llm.ollama_client",
    "rag_benchmark.standard_rag",
    "rag_benchmark.standard_rag.prompts",
    "rag_benchmark.standard_rag.pipeline",
    "rag_benchmark.agentic_rag",
    "rag_benchmark.agentic_rag.state",
    "rag_benchmark.agentic_rag.prompts",
    "rag_benchmark.agentic_rag.planner",
    "rag_benchmark.agentic_rag.evidence_checker",
    "rag_benchmark.agentic_rag.query_rewriter",
    "rag_benchmark.agentic_rag.synthesizer",
    "rag_benchmark.agentic_rag.verifier",
    "rag_benchmark.agentic_rag.orchestrator",
    "rag_benchmark.evaluation",
    "rag_benchmark.evaluation.answer_metrics",
    "rag_benchmark.evaluation.retrieval_metrics",
    "rag_benchmark.evaluation.efficiency_metrics",
    "rag_benchmark.evaluation.statistics",
    "rag_benchmark.evaluation.plots",
    "rag_benchmark.evaluation.comparison",
    "rag_benchmark.experiments",
    "rag_benchmark.experiments.result_store",
    "rag_benchmark.experiments.runner",
    "rag_benchmark.cli",
]


@pytest.mark.unit
@pytest.mark.parametrize("mod_path", MODULE_PATHS)
def test_module_import_clean(mod_path: str) -> None:
    """Ensure every planned module imports cleanly without circular references."""
    mod = importlib.import_module(mod_path)
    assert mod is not None
