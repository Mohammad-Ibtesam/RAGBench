"""Query rewriter for targeted retrieval retries (Milestone 10 Contract).

Authoritative contract: AGENTS.md Section 6 (M10).
Generates targeted queries focused specifically on missing information or newly
identified intermediate entities, filtering duplicates and empty queries.
"""

from __future__ import annotations

import json
from typing import Any

from rag_benchmark.agentic_rag.prompts import build_query_rewriter_prompt
from rag_benchmark.llm.base import LLMClient, LLMResponseFormatError
from rag_benchmark.schemas import EvidenceBundle, QueryRewriteResult


def rewrite_queries(
    question: str,
    missing_items: list[str],
    evidence: EvidenceBundle,
    llm: LLMClient,
) -> list[str]:
    """Generate targeted search queries for missing or insufficient evidence.

    Args:
        question: Original question.
        missing_items: List of missing facts or entity targets identified by evidence checker.
        evidence: Current evidence bundle with established entities.
        llm: Language model client.

    Returns:
        List of distinct, non-empty query strings not already searched.

    Raises:
        ValueError: If question is empty.
        LLMResponseFormatError: If LLM returns invalid JSON or non-list queries.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    cleaned_missing = [item.strip() for item in missing_items if isinstance(item, str) and item.strip()]
    if not cleaned_missing:
        return []

    messages = build_query_rewriter_prompt(question.strip(), cleaned_missing, evidence)
    response = llm.generate(
        messages=messages,
        temperature=0.0,
        response_schema=QueryRewriteResult,
    )

    try:
        payload: Any = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise LLMResponseFormatError(
            f"Query rewriter returned invalid JSON: {exc.msg}"
        ) from exc

    if not isinstance(payload, dict):
        raise LLMResponseFormatError(
            f"Query rewriter response must be a JSON object, got {type(payload).__name__}."
        )

    raw_queries = payload.get("rewritten_queries")
    if not isinstance(raw_queries, list):
        raise LLMResponseFormatError(
            "Query rewriter response 'rewritten_queries' must be a list."
        )

    prior_queries = {sq.strip().lower() for sq in evidence.sub_question_results.keys()}
    for results in evidence.sub_question_results.values():
        for res in results:
            if res.query.strip():
                prior_queries.add(res.query.strip().lower())

    filtered: list[str] = []
    seen: set[str] = set()
    for item in raw_queries:
        if not isinstance(item, str):
            raise LLMResponseFormatError("Each rewritten query must be a string.")
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in prior_queries or key in seen:
            continue
        seen.add(key)
        filtered.append(cleaned)

    return filtered
