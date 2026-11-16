"""Visualization and headless plot generation (Milestone 16 Contract).

Authoritative contract: AGENTS.md Section 6 (M16).
Generates publication-ready figures directly from persisted experiment results:
- answer_quality.png: EM and F1 comparison with confidence intervals
- efficiency.png: Latency, call count, and token usage comparison
- per_question_outcomes.png: Distribution of wins, ties, and regressions
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def generate_answer_quality_plot(
    summary_data: dict[str, Any], output_path: Path | str
) -> None:
    """Generate answer quality comparison plot (EM and F1).

    Args:
        summary_data: Metrics summary dictionary.
        output_path: Target PNG file path.

    Raises:
        NotImplementedError: Stubbed until Milestone 16 implementation.
    """
    raise NotImplementedError(
        "M16 not implemented yet: generate_answer_quality_plot will render answer quality figure."
    )


def generate_efficiency_plot(
    summary_data: dict[str, Any], output_path: Path | str
) -> None:
    """Generate efficiency and cost comparison plot.

    Args:
        summary_data: Efficiency metrics dictionary.
        output_path: Target PNG file path.

    Raises:
        NotImplementedError: Stubbed until Milestone 16 implementation.
    """
    raise NotImplementedError(
        "M16 not implemented yet: generate_efficiency_plot will render efficiency figure."
    )


def generate_per_question_outcomes_plot(
    comparison_data: list[dict[str, Any]], output_path: Path | str
) -> None:
    """Generate paired per-question outcome distribution plot (wins/ties/regressions).

    Args:
        comparison_data: List of paired per-question comparison records.
        output_path: Target PNG file path.

    Raises:
        NotImplementedError: Stubbed until Milestone 16 implementation.
    """
    raise NotImplementedError(
        "M16 not implemented yet: generate_per_question_outcomes_plot will render outcomes figure."
    )
