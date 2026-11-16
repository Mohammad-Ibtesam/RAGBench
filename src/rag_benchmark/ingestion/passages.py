"""Passage normalization and ID generation (Milestone 2 Contract).

This module handles converting HotpotQA article contexts into standardized,
searchable Passage objects, establishing deterministic passage identifiers,
and preserving article boundaries and sentence index mappings.

Authoritative contract: AGENTS.md Section 6 (M2).
"""

from __future__ import annotations

import re
from typing import Any

from rag_benchmark.schemas import Passage


def create_passage_id(example_id: str, title: str, index: int) -> str:
    """Generate a stable, deterministic identifier for a candidate passage.

    ID format: {example_id}_{sanitized_title}_{index}
    Guarantees example isolation and cross-question collision prevention.

    Args:
        example_id: Owning question ID.
        title: Article or passage title.
        index: Passage index within the question's candidate list.

    Returns:
        Deterministic string identifier.
    """
    sanitized_title = re.sub(r"[^a-zA-Z0-9_\-]+", "_", title).strip("_").lower()
    return f"{example_id}_{sanitized_title}_{index}"


def normalize_context(example_id: str, context: list[Any]) -> list[Passage]:
    """Convert raw HotpotQA context entries into structured Passage objects.

    Args:
        example_id: Identifier of the question owning this context.
        context: List of [title, list_of_sentences] items from HotpotQA schema.

    Returns:
        List of normalized Passage objects.

    Raises:
        NotImplementedError: Stubbed until Milestone 2 implementation.
    """
    raise NotImplementedError(
        "M2 not implemented yet: normalize_context will convert raw article contexts into Passages."
    )


def normalize_passage(passage: Passage) -> Passage:
    """Clean passage text without altering semantic meaning or entity references.

    Args:
        passage: Raw Passage object.

    Returns:
        Normalized Passage object with cleaned whitespace and preserved title.

    Raises:
        NotImplementedError: Stubbed until Milestone 2 implementation.
    """
    raise NotImplementedError(
        "M2 not implemented yet: normalize_passage will perform text normalization."
    )
