"""Headless plots generated from persisted experiment summaries."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


_SYSTEMS = ("standard", "agentic")


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _system_rows(summary_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if all(isinstance(summary_data.get(name), dict) for name in _SYSTEMS):
        return {name: summary_data[name] for name in _SYSTEMS}

    raw_rows = summary_data.get("systems", summary_data.get("rows"))
    if isinstance(raw_rows, list):
        rows = {
            str(row.get("system")): row
            for row in raw_rows
            if isinstance(row, dict) and row.get("system") is not None
        }
        return {name: rows[name] for name in _SYSTEMS if name in rows}

    raise ValueError(
        "summary_data must map system names to metrics or contain a 'systems' row list."
    )


def _save_figure(fig: Any, output_path: Path | str) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", dpi=160, bbox_inches="tight")


def generate_answer_quality_plot(
    summary_data: dict[str, Any], output_path: Path | str
) -> None:
    """Plot persisted mean Exact Match and token F1 for each system."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import numpy as np

    rows = _system_rows(summary_data)
    metrics = ("exact_match", "f1")
    values = {
        system: [_number(rows[system].get(metric)) for metric in metrics]
        for system in rows
    }
    if not rows or not any(value is not None for row in values.values() for value in row):
        raise ValueError("summary_data contains no usable answer-quality metrics.")

    fig, axis = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(metrics), dtype=float)
    width = 0.34
    for offset, system in enumerate(_SYSTEMS):
        if system not in values:
            continue
        heights = [value if value is not None else 0.0 for value in values[system]]
        bars = axis.bar(
            x + (offset - 0.5) * width,
            heights,
            width,
            label=system.capitalize(),
        )
        for bar, value in zip(bars, values[system]):
            if value is not None:
                axis.annotate(
                    f"{value:.3f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    axis.set_xticks(x, ["Exact Match", "Token F1"])
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Mean score")
    axis.set_title("Answer quality")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    _save_figure(fig, output_path)
    plt.close(fig)


def generate_efficiency_plot(
    summary_data: dict[str, Any], output_path: Path | str
) -> None:
    """Plot persisted per-example mean operational costs."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import numpy as np

    rows = _system_rows(summary_data)
    metrics = (
        ("latency_ms_mean", "Latency (ms)"),
        ("retrieval_calls_mean", "Retrieval calls"),
        ("llm_calls_mean", "LLM calls"),
        ("total_tokens_mean", "Total tokens"),
    )
    if not rows or not any(
        _number(rows[system].get(key)) is not None
        for system in rows
        for key, _ in metrics
    ):
        raise ValueError("summary_data contains no usable efficiency metrics.")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for axis, (key, title) in zip(axes.flat, metrics):
        systems = [
            system for system in _SYSTEMS if system in rows
        ]
        values = [_number(rows[system].get(key)) for system in systems]
        present = [
            (system, value)
            for system, value in zip(systems, values)
            if value is not None
        ]
        axis.set_title(title)
        if present:
            positions = np.arange(len(present))
            bars = axis.bar(
                positions,
                [value for _, value in present],
                color=["#4C78A8" if name == "standard" else "#F58518" for name, _ in present],
            )
            axis.set_xticks(positions, [name.capitalize() for name, _ in present])
            for bar, (_, value) in zip(bars, present):
                axis.annotate(
                    f"{value:g}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        else:
            axis.text(0.5, 0.5, "No measurements", ha="center", va="center")
            axis.set_xticks([])
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Efficiency per example (means of measured values)")
    fig.tight_layout()
    _save_figure(fig, output_path)
    plt.close(fig)


def generate_per_question_outcomes_plot(
    comparison_data: list[dict[str, Any]], output_path: Path | str
) -> None:
    """Plot the counts of per-question wins, ties, and regressions."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    counts = {"win": 0, "tie": 0, "regression": 0}
    for record in comparison_data:
        if not isinstance(record, dict):
            raise TypeError("comparison_data must contain dictionaries.")
        outcome = record.get("outcome")
        if outcome not in counts:
            raise ValueError(f"Unknown paired outcome {outcome!r}.")
        counts[outcome] += 1
    if not comparison_data:
        raise ValueError("comparison_data cannot be empty.")

    fig, axis = plt.subplots(figsize=(6, 4))
    labels = ["Wins", "Ties", "Regressions"]
    keys = ["win", "tie", "regression"]
    bars = axis.bar(
        labels,
        [counts[key] for key in keys],
        color=["#54A24B", "#9D9DA1", "#E45756"],
    )
    for bar, key in zip(bars, keys):
        axis.annotate(
            str(counts[key]),
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )
    axis.set_ylabel("Questions")
    axis.set_title("Per-question outcome by token F1")
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.25)
    _save_figure(fig, output_path)
    plt.close(fig)
