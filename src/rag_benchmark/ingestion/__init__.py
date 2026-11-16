"""Data ingestion, dataset loading, and passage normalization."""

from rag_benchmark.ingestion.hotpotqa import (
    load_hotpotqa,
    select_sample,
    to_question_input,
)
from rag_benchmark.ingestion.passages import (
    create_passage_id,
    normalize_context,
    normalize_passage,
)

__all__ = [
    "load_hotpotqa",
    "select_sample",
    "to_question_input",
    "create_passage_id",
    "normalize_context",
    "normalize_passage",
]
