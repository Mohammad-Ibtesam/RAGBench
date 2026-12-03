"""Agent planner: question classification and decomposition (Milestone 8 Contract).

Authoritative contract: AGENTS.md Section 6 (M8).
Decomposes complex multi-hop/comparison questions into focused sub-questions
while keeping simple lookup questions intact (1 sub-question).
Enforces maximum sub-question limit and validates structured output.
"""

from __future__ import annotations

import json
from typing import Any

from rag_benchmark.agentic_rag.prompts import build_planner_prompt
from rag_benchmark.llm.base import LLMClient, LLMResponseFormatError
from rag_benchmark.schemas import QuestionPlan, QuestionType


def plan_question(
    question: str,
    llm: LLMClient,
    max_sub_questions: int = 3,
) -> QuestionPlan:
    """Analyze question and produce a structured QuestionPlan.

    Args:
        question: User question text.
        llm: Language model client.
        max_sub_questions: Upper bound on decomposed sub-questions.

    Returns:
        Validated QuestionPlan.

    Raises:
        ValueError: If question is empty or max_sub_questions < 1.
        LLMResponseFormatError: If the LLM returns malformed or invalid plan JSON.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if isinstance(max_sub_questions, bool) or max_sub_questions < 1:
        raise ValueError(f"max_sub_questions must be at least 1, got {max_sub_questions}")

    clean_question = question.strip()
    messages = build_planner_prompt(clean_question, max_sub_questions=max_sub_questions)
    response = llm.generate(
        messages=messages,
        temperature=0.0,
        response_schema=QuestionPlan,
    )

    try:
        payload: Any = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise LLMResponseFormatError(f"Planner returned invalid JSON: {exc.msg}") from exc

    if not isinstance(payload, dict):
        raise LLMResponseFormatError(
            f"Planner response must be a JSON object, got {type(payload).__name__}."
        )

    raw_type = payload.get("question_type")
    if not isinstance(raw_type, str):
        raise LLMResponseFormatError("Planner response missing string 'question_type'.")
    try:
        question_type = QuestionType(raw_type.strip().lower())
    except ValueError as exc:
        raise LLMResponseFormatError(f"Invalid question_type {raw_type!r}.") from exc

    raw_subs = payload.get("sub_questions")
    if not isinstance(raw_subs, list):
        raise LLMResponseFormatError("Planner response 'sub_questions' must be a list.")

    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw_subs:
        if not isinstance(item, str):
            raise LLMResponseFormatError("Each sub_question must be a string.")
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(cleaned)

    if not deduped:
        raise LLMResponseFormatError("Planner returned no non-empty sub_questions.")

    limit = 1 if question_type == QuestionType.LOOKUP else max_sub_questions
    sub_questions = deduped[:limit]

    raw_note = payload.get("reasoning_note", "")
    if raw_note is None:
        reasoning_note = ""
    elif isinstance(raw_note, str):
        reasoning_note = raw_note.strip()
    else:
        raise LLMResponseFormatError("Planner response 'reasoning_note' must be a string.")

    return QuestionPlan(
        question_type=question_type,
        sub_questions=sub_questions,
        reasoning_note=reasoning_note,
    )
