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
    Returns: Deterministic string identifier.
    """
    sanitized_title = re.sub(r"[^a-zA-Z0-9_\-]+", "_", title).strip("_").lower()
    return f"{example_id}_{sanitized_title}_{index}"


def normalize_context(example_id: str, context: list[Any]) -> list[Passage]:
    """Convert raw HotpotQA context entries into structured Passage objects.
    Args:
        example_id: Identifier of the question owning this context.
        context: List of [title, list_of_sentences] items from HotpotQA schema.
    Returns: List of normalized Passage objects.
    """
    passages: list[Passage] = []
    for article_index, article in enumerate(context):
        if (
            not isinstance(article, list)
            or len(article) != 2
            or not isinstance(article[0], str)
            or not article[0].strip()
            or not isinstance(article[1], list)
        ): raise ValueError(
            f"Example {example_id} context item {article_index} must be "
            "[title, list_of_sentences]."
        )
        title = article[0].strip()
        sentences: list[str] = []
        for sent_index, sentence in enumerate(article[1]):
            if not isinstance(sentence, str):
                raise ValueError(
                    f"Example {example_id} article {title!r} sentence {sent_index} "
                    "must be a string."
                )
            sentences.append(sentence)

        body = " ".join(sentences).strip()
        text = f"{title}\n{body}" if body else title

        passage = Passage(
            passage_id=create_passage_id(example_id, title, article_index),
            example_id=example_id,
            title=title,
            text=text,
            sentence_indices=list(range(len(sentences))),
            metadata={
                "article_index": article_index,
                "sentence_count": len(sentences),
            },
        )
        passages.append(normalize_passage(passage))
    return passages


def normalize_passage(passage: Passage) -> Passage:
    """Clean passage text without altering semantic meaning or entity references.
    Args:passage: Raw Passage object.
    Returns: Normalized Passage object with cleaned whitespace and preserved title.
    """
    # Collapse runs of whitespace to single spaces; strip leading/trailing
    cleaned_text = re.sub(r"\s+", " ", passage.text).strip()

    # Ensure title still leads the text (title\nbody format)
    title = passage.title.strip()
    if cleaned_text.startswith(title):
        after_title = cleaned_text[len(title):].lstrip()
        cleaned_text = f"{title}\n{after_title}" if after_title else title

    return Passage(
        passage_id=passage.passage_id,
        example_id=passage.example_id,
        title=title,
        text=cleaned_text,
        sentence_indices=passage.sentence_indices,
        metadata=passage.metadata
    )
