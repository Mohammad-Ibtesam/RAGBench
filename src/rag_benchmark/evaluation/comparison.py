"""Paired comparison and alignment module (Milestone 14 & 16 Contract).

Authoritative contract: AGENTS.md Section 6 (M14, M16) and Section 7.
Aligns Standard RAG and Agentic RAG results on identical example IDs,
computes paired differences, and categorizes per-question wins, ties, and regressions.
"""

from __future__ import annotations

from typing import Any

from rag_benchmark.schemas import (
    BenchmarkExample,
    PairedComparisonResult,
    RAGRunResult,
)


def compare_paired_runs(
    standard_results: list[RAGRunResult],
    agentic_results: list[RAGRunResult],
    examples: list[BenchmarkExample],
) -> dict[str, Any]:
    """Align paired run results by example_id and compute paired outcomes.

    Requires:
        - Exact 1-to-1 matching of example IDs between standard and agentic runs.
        - Zero duplicate example IDs.
        - Gold answers present in BenchmarkExamples.

    Args:
        standard_results: Standard RAG run outputs.
        agentic_results: Agentic RAG run outputs.
        examples: Benchmark examples containing gold annotations.

    Returns:
        Dictionary containing:
        - paired_records: list[PairedComparisonResult]
        - summary: aggregate deltas, win/tie/regression counts
        - statistical_tests: bootstrap CI and McNemar results

    Raises:
        ValueError: If example sets do not align or duplicates exist.
        NotImplementedError: Stubbed until Milestone 14/16 implementation.
    """
    std_ids = [r.example_id for r in standard_results]
    agent_ids = [r.example_id for r in agentic_results]

    if len(std_ids) != len(set(std_ids)):
        raise ValueError("Duplicate example_id detected in Standard RAG results.")
    if len(agent_ids) != len(set(agent_ids)):
        raise ValueError("Duplicate example_id detected in Agentic RAG results.")
    if set(std_ids) != set(agent_ids):
        raise ValueError(
            f"Mismatched example IDs between runs: {len(set(std_ids) ^ set(agent_ids))} differences."
        )

    raise NotImplementedError(
        "M14/M16 not implemented yet: compare_paired_runs will evaluate paired results."
    )
