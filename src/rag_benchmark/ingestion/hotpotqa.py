"""HotpotQA dataset adapter and sampling module (Milestone 1 Contract).

This module is responsible for loading the official HotpotQA dev dataset,
parsing context articles into structured candidate passages, preserving
gold answers and supporting-fact annotations in evaluation-only fields,
and selecting deterministic fixed-size samples.

Authoritative contract: AGENTS.md Section 6 (M1) and Section 8.
"""

from __future__ import annotations

from pathlib import Path

from rag_benchmark.schemas import BenchmarkExample, QuestionInput


def load_hotpotqa(path: Path | str, split: str = "dev") -> list[BenchmarkExample]:
    """Load and parse the HotpotQA dataset file into BenchmarkExample objects.

    Args:
        path: File path to the HotpotQA JSON file.
        split: Dataset split ('dev' or 'train'). Defaults to 'dev'.

    Returns:
        List of parsed BenchmarkExample objects.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If the file format or schema is invalid.
        NotImplementedError: Stubbed until Milestone 1 implementation.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"HotpotQA dataset file not found at: {file_path}. "
            "Please provide the file or use synthetic test fixtures."
        )
    raise NotImplementedError(
        "M1 not implemented yet: load_hotpotqa will parse official HotpotQA dev JSON."
    )


def select_sample(
    examples: list[BenchmarkExample], limit: int, seed: int = 42
) -> list[BenchmarkExample]:
    """Deterministically select a fixed sample of benchmark examples.

    Args:
        examples: Full list of benchmark examples.
        limit: Number of examples to select (e.g. 250 for main run, 5 for smoke test).
        seed: Random seed for deterministic selection. Defaults to 42.

    Returns:
        Sampled list of BenchmarkExample objects of length min(limit, len(examples)).

    Raises:
        ValueError: If limit <= 0.
        NotImplementedError: Stubbed until Milestone 1 implementation.
    """
    if limit <= 0:
        raise ValueError(f"Sample limit must be positive, got {limit}")
    raise NotImplementedError(
        "M1 not implemented yet: select_sample will perform deterministic sampling."
    )


def to_question_input(example: BenchmarkExample) -> QuestionInput:
    """Convert a BenchmarkExample into a runtime QuestionInput.

    Strips all gold answers, supporting facts, and evaluation annotations
    to guarantee zero label leakage into answering pipelines.

    Args:
        example: The benchmark example containing full data.

    Returns:
        Clean QuestionInput with only example_id, question, and candidate passages.
    """
    return example.to_question_input()
