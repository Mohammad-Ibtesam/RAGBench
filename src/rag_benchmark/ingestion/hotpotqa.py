"""HotpotQA dataset adapter and sampling module (Milestone 1).

Loads the official HotpotQA JSON array (distractor or fullwiki dev/train),
turns each context article into one candidate ``Passage``, and keeps gold
answers and supporting facts on ``BenchmarkExample`` only.

Passage text is the article title plus its sentences joined in order.
Further whitespace normalization stays in Milestone 2.

Authoritative contract: AGENTS.md Section 6 (M1) and Section 8.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from rag_benchmark.ingestion.passages import create_passage_id
from rag_benchmark.schemas import BenchmarkExample, Passage, QuestionInput, SupportingFact

_ALLOWED_SPLITS = frozenset({"dev", "train"})
_RUNTIME_KEYS = frozenset({"example_id", "question", "passages"})


def load_hotpotqa(path: Path | str, split: str = "dev") -> list[BenchmarkExample]:
    """Load and parse a HotpotQA JSON file into BenchmarkExample objects.

    The official distractor file is a JSON array of examples. ``split`` is
    recorded on each example because the file itself does not contain a split
    field. This function does not download data.

    Args:
        path: File path to the HotpotQA JSON file.
        split: Dataset split (``dev`` or ``train``). Defaults to ``dev``.

    Returns:
        Parsed examples in file order.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If the split, JSON, or example schema is invalid.
    """
    if split not in _ALLOWED_SPLITS:
        allowed = ", ".join(sorted(_ALLOWED_SPLITS))
        raise ValueError(f"HotpotQA split must be one of: {allowed}. Got {split!r}.")

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"HotpotQA dataset file not found at: {file_path}. "
            "Place hotpot_dev_distractor_v1.json at data/raw/ or pass a fixture path. "
            "The loader does not download the dataset."
        )
    if not file_path.is_file():
        raise ValueError(f"HotpotQA path must be a JSON file, got directory: {file_path}.")

    try:
        raw_text = file_path.read_text(encoding="utf-8-sig")
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"HotpotQA file is not valid JSON ({file_path}): {exc.msg} at line {exc.lineno}."
        ) from exc

    if not isinstance(payload, list):
        raise ValueError(
            "HotpotQA file must be a JSON array of examples "
            f"(official distractor schema). Got {type(payload).__name__}."
        )

    examples: list[BenchmarkExample] = []
    seen_ids: set[str] = set()
    for index, record in enumerate(payload):
        example = _parse_example(record, index=index, split=split)
        if example.example_id in seen_ids:
            raise ValueError(
                f"Duplicate HotpotQA example id {example.example_id!r} at record {index}."
            )
        seen_ids.add(example.example_id)
        examples.append(example)
    return examples


def select_sample(
    examples: list[BenchmarkExample], limit: int, seed: int = 42
) -> list[BenchmarkExample]:
    """Deterministically select a fixed sample of benchmark examples.

    Examples are ordered by ``example_id`` before sampling, so the sample
    depends on ids, ``limit``, and ``seed`` rather than input order.
    ``random.Random(seed).sample`` draws ``limit`` examples when the pool is
    larger than ``limit``. When ``limit`` covers the whole pool, the full set
    is returned in a seed-dependent order.

    Args:
        examples: Benchmark examples to sample from.
        limit: Number of examples to select. Must be positive.
        seed: Random seed. Defaults to 42.

    Returns:
        A new list of length ``min(limit, len(examples))``.

    Raises:
        ValueError: If ``limit`` or ``seed`` is invalid, or ids are duplicated.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError(f"Sample limit must be a positive integer, got {limit!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Sample seed must be an integer, got {seed!r}.")

    ids = [example.example_id for example in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("Cannot sample examples with duplicate example_id values.")

    ordered = sorted(examples, key=lambda example: example.example_id)
    rng = random.Random(seed)
    if limit >= len(ordered):
        chosen = list(ordered)
        rng.shuffle(chosen)
        return chosen
    return rng.sample(ordered, limit)


def to_question_input(example: BenchmarkExample) -> QuestionInput:
    """Convert a BenchmarkExample into a runtime QuestionInput.

    The result contains only ``example_id``, ``question``, and candidate
    passages. Gold answers and supporting-fact annotations stay on the
    benchmark example.
    """
    question_input = example.to_question_input()
    leaked = set(question_input.to_dict()) - _RUNTIME_KEYS
    if leaked:
        names = ", ".join(sorted(leaked))
        raise RuntimeError(f"QuestionInput leaked evaluation fields: {names}.")
    return question_input


def _parse_example(record: Any, *, index: int, split: str) -> BenchmarkExample:
    if not isinstance(record, dict):
        raise ValueError(
            f"HotpotQA record {index} must be an object, got {type(record).__name__}."
        )

    example_id = _require_text(record, "_id", index)
    question = _require_text(record, "question", index)
    answer = _require_text(record, "answer", index)
    passages = _passages_from_context(example_id, record.get("context"), index)
    supporting_facts = _parse_supporting_facts(record.get("supporting_facts"), example_id)
    _validate_supporting_facts(supporting_facts, passages, example_id)

    title_to_passage_id = {passage.title: passage.passage_id for passage in passages}
    supporting_document_ids: list[str] = []
    for fact in supporting_facts:
        passage_id = title_to_passage_id[fact.title]
        if passage_id not in supporting_document_ids:
            supporting_document_ids.append(passage_id)

    question_type = record.get("type")
    if question_type is not None and not isinstance(question_type, str):
        raise ValueError(f"Example {example_id} field 'type' must be a string when present.")

    level = record.get("level")
    if level is not None and not isinstance(level, str):
        raise ValueError(f"Example {example_id} field 'level' must be a string when present.")

    return BenchmarkExample(
        example_id=example_id,
        question=question,
        passages=passages,
        dataset_name="hotpotqa",
        gold_answers=[answer],
        supporting_facts=supporting_facts,
        supporting_document_ids=supporting_document_ids,
        question_type_gold=question_type,
        metadata={
            "split": split,
            "level": level,
            "source_format": "hotpotqa_json",
        },
    )


def _require_text(record: dict[str, Any], key: str, index: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        example_hint = record.get("_id", index)
        raise ValueError(
            f"HotpotQA record {example_hint!r} is missing a non-empty string field {key!r}."
        )
    return value.strip()


def _passages_from_context(example_id: str, context: Any, index: int) -> list[Passage]:
    if not isinstance(context, list) or not context:
        raise ValueError(
            f"Example {example_id} field 'context' must be a non-empty list of "
            "[title, sentences] articles."
        )

    passages: list[Passage] = []
    for article_index, article in enumerate(context):
        if (
            not isinstance(article, list)
            or len(article) != 2
            or not isinstance(article[0], str)
            or not article[0].strip()
            or not isinstance(article[1], list)
        ):
            raise ValueError(
                f"Example {example_id} context item {article_index} must be "
                "[title, list_of_sentences]."
            )
        title = article[0].strip()
        sentences: list[str] = []
        for sentence_index, sentence in enumerate(article[1]):
            if not isinstance(sentence, str):
                raise ValueError(
                    f"Example {example_id} article {title!r} sentence {sentence_index} "
                    "must be a string."
                )
            sentences.append(sentence)
        body = " ".join(sentences).strip()
        text = f"{title}\n{body}" if body else title
        passages.append(
            Passage(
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
        )
    return passages


def _parse_supporting_facts(raw_facts: Any, example_id: str) -> list[SupportingFact]:
    if not isinstance(raw_facts, list):
        raise ValueError(
            f"Example {example_id} field 'supporting_facts' must be a list of "
            "[title, sentence_index] pairs."
        )
    facts: list[SupportingFact] = []
    for fact_index, item in enumerate(raw_facts):
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not item[0].strip()
            or isinstance(item[1], bool)
            or not isinstance(item[1], int)
        ):
            raise ValueError(
                f"Example {example_id} supporting_facts[{fact_index}] must be "
                "[title, sentence_index]."
            )
        if item[1] < 0:
            raise ValueError(
                f"Example {example_id} supporting fact sentence index must be >= 0, "
                f"got {item[1]}."
            )
        facts.append(SupportingFact(title=item[0].strip(), sentence_idx=item[1]))
    return facts


def _validate_supporting_facts(
    facts: list[SupportingFact], passages: list[Passage], example_id: str
) -> None:
    by_title = {passage.title: passage for passage in passages}
    for fact in facts:
        passage = by_title.get(fact.title)
        if passage is None:
            raise ValueError(
                f"Example {example_id} supporting fact title {fact.title!r} "
                "is not present in context."
            )
        if fact.sentence_idx not in passage.sentence_indices:
            raise ValueError(
                f"Example {example_id} supporting fact {fact.title!r} "
                f"sentence {fact.sentence_idx} is outside the article "
                f"({len(passage.sentence_indices)} sentences)."
            )
