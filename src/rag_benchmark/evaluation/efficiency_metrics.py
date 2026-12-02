"""Efficiency and computational-cost aggregation across benchmark runs."""

from __future__ import annotations

import math
from typing import Any

from rag_benchmark.schemas import RAGRunResult


def _read_number(
    result: RAGRunResult,
    key: str,
    *,
    aliases: tuple[str, ...] = (),
) -> float | None:
    for candidate in (key, *aliases):
        value = result.metrics.get(candidate)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Run {result.example_id!r} metric {candidate!r} must be numeric or None."
                )
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"Run {result.example_id!r} metric {candidate!r} must be finite and non-negative."
                )
            return float(value)
    return None


def calculate_efficiency_metrics(run_results: list[RAGRunResult]) -> dict[str, Any]:
    """Aggregate run costs and expose how much data was actually measured.

    Args:
        run_results: List of RAGRunResult items from a system run.

    Returns:
        Totals and per-run means for calls, passages, latency, and tokens.
        Each measure includes a count of available values and missing values;
        token/latency totals and means are ``None`` when no values are known.
    """
    measures: dict[str, list[float | None]] = {
        "retrieval_calls": [],
        "llm_calls": [],
        "unique_passages_retrieved": [],
        "latency_ms": [],
        "prompt_tokens": [],
        "completion_tokens": [],
        "total_tokens": [],
    }

    for result in run_results:
        for key in ("retrieval_calls", "llm_calls", "unique_passages_retrieved"):
            measures[key].append(_read_number(result, key))
        measures["latency_ms"].append(_read_number(result, "latency_ms"))
        measures["prompt_tokens"].append(
            _read_number(result, "prompt_tokens", aliases=("total_prompt_tokens",))
        )
        measures["completion_tokens"].append(
            _read_number(
                result, "completion_tokens", aliases=("total_completion_tokens",)
            )
        )
        total_tokens = _read_number(result, "total_tokens")
        if total_tokens is None:
            prompt = measures["prompt_tokens"][-1]
            completion = measures["completion_tokens"][-1]
            if prompt is not None and completion is not None:
                total_tokens = prompt + completion
        measures["total_tokens"].append(total_tokens)

    summary: dict[str, Any] = {"run_count": len(run_results)}
    for name, values in measures.items():
        present = [value for value in values if value is not None]
        total = sum(present)
        summary[f"{name}_total"] = total if present or name in {
            "retrieval_calls",
            "llm_calls",
            "unique_passages_retrieved",
        } else None
        summary[f"{name}_mean"] = total / len(present) if present else None
        summary[f"{name}_measured_runs"] = len(present)
        summary[f"{name}_missing_runs"] = len(run_results) - len(present)
    return summary
