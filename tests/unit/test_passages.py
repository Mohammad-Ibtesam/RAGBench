"""Unit tests for passage normalization and ID generation (Milestone 2)."""

from __future__ import annotations

import pytest

from rag_benchmark.ingestion.passages import (
    create_passage_id,
    normalize_context,
    normalize_passage,
)
from rag_benchmark.schemas import Passage


@pytest.mark.unit
def test_create_passage_id_is_deterministic_and_isolated() -> None:
    id1 = create_passage_id("ex1", "Scott Derrickson", 0)
    id2 = create_passage_id("ex1", "Scott Derrickson", 0)
    id_other_ex = create_passage_id("ex2", "Scott Derrickson", 0)
    id_other_idx = create_passage_id("ex1", "Scott Derrickson", 1)

    assert id1 == id2 == "ex1_scott_derrickson_0"
    assert id1 != id_other_ex
    assert id1 != id_other_idx


@pytest.mark.unit
def test_normalize_context_preserves_articles_and_positions() -> None:
    context = [
        ["Alpha Title", ["First sentence.", "Second   sentence."]],
        ["Beta Title", ["Only sentence."]],
    ]
    passages = normalize_context("ex-1", context)

    assert len(passages) == 2
    assert passages[0].title == "Alpha Title"
    assert passages[0].example_id == "ex-1"
    assert passages[0].sentence_indices == [0, 1]
    assert passages[0].text == "Alpha Title\nFirst sentence. Second sentence."
    assert passages[1].title == "Beta Title"
    assert passages[1].sentence_indices == [0]
    assert passages[1].text == "Beta Title\nOnly sentence."


@pytest.mark.unit
def test_normalize_context_empty_and_short_passages() -> None:
    context = [
        ["Empty Body", []],
        ["Short", ["Hi."]],
    ]
    passages = normalize_context("ex-empty", context)

    assert passages[0].text == "Empty Body"
    assert passages[0].sentence_indices == []
    assert passages[1].text == "Short\nHi."
    assert passages[1].sentence_indices == [0]


@pytest.mark.unit
def test_normalize_passage_preserves_unicode_and_punctuation() -> None:
    raw = Passage(
        passage_id="ex-u_cafe_0",
        example_id="ex-u",
        title="Café — Müller",
        text="Café — Müller\n  Pina   Bausch created Café — Müller in 1978!  ",
        sentence_indices=[0],
    )
    cleaned = normalize_passage(raw)

    assert cleaned.title == "Café — Müller"
    assert cleaned.text == "Café — Müller\nPina Bausch created Café — Müller in 1978!"
    assert cleaned.sentence_indices == [0]


@pytest.mark.unit
def test_normalize_context_rejects_malformed_article() -> None:
    with pytest.raises(ValueError, match="context item"):
        normalize_context("ex-bad", [["OnlyTitle"]])

