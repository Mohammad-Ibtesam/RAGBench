"""Article-level retrieval metrics for HotpotQA supporting evidence."""

from __future__ import annotations

from typing import Any

from rag_benchmark.schemas import Passage, SupportingFact


def supporting_fact_metrics(
    retrieved_passages: list[str] | list[Passage],
    gold_supporting_facts: list[SupportingFact],
    passage_metadata_map: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Score whether retrieved passages contain gold supporting article titles.

    Args:
        retrieved_passages: Passage objects, passage IDs, or article titles.
        gold_supporting_facts: Sentence-level annotations collapsed to unique titles.
        passage_metadata_map: Optional mapping from passage IDs to a Passage,
            a title string, or metadata containing a ``title`` field.

    Returns:
        Precision, recall, and F1 over unique article titles. If both sets are
        empty, all three metrics are 1.0; if only the gold set is empty,
        precision and recall are both 0.0 when anything was retrieved.
    """
    metadata = passage_metadata_map or {}
    retrieved_titles: set[str] = set()

    for item in retrieved_passages:
        if isinstance(item, Passage):
            title = item.title
        elif isinstance(item, str):
            mapped = metadata.get(item)
            if isinstance(mapped, Passage):
                title = mapped.title
            elif isinstance(mapped, str):
                title = mapped
            elif isinstance(mapped, dict):
                title = mapped.get("title")
            else:
                # Without a mapping, a string is treated as an article title.
                title = item
        else:
            raise TypeError("retrieved_passages must contain Passage objects or strings.")

        if isinstance(title, str) and title:
            retrieved_titles.add(title)

    gold_titles = {fact.title for fact in gold_supporting_facts}
    if not retrieved_titles and not gold_titles:
        precision = recall = f1 = 1.0
    elif not retrieved_titles or not gold_titles:
        precision = recall = f1 = 0.0
    else:
        overlap = len(retrieved_titles & gold_titles)
        precision = overlap / len(retrieved_titles)
        recall = overlap / len(gold_titles)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

    return {
        "supporting_fact_precision": precision,
        "supporting_fact_recall": recall,
        "supporting_fact_f1": f1,
    }
