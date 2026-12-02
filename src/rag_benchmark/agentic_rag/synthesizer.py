"""Answer synthesizer: combining evidence into cited answers (Milestone 11 Contract).

Authoritative contract: AGENTS.md Section 6 (M11) and Section 11.
Synthesizes concise responses grounded strictly in retrieved candidate evidence,
with explicit passage ID citations and structured uncertainty when evidence is incomplete.
"""

from __future__ import annotations

import json
import re
from typing import Any

from rag_benchmark.agentic_rag.prompts import build_synthesizer_prompt
from rag_benchmark.llm.base import LLMClient, LLMResponseFormatError
from rag_benchmark.schemas import DraftAnswer, EvidenceBundle, QuestionPlan


def synthesize_answer(
    question: str,
    plan: QuestionPlan,
    evidence: EvidenceBundle,
    llm: LLMClient,
) -> DraftAnswer:
    """Synthesize an answer from retrieved evidence and plan.

    Args:
        question: Original question.
        plan: Executed QuestionPlan.
        evidence: Aggregated EvidenceBundle.
        llm: Language model client.

    Returns:
        DraftAnswer with answer text, cited passage IDs, and partial flags.

    Raises:
        ValueError: If question is empty or plan has no sub-questions.
        LLMResponseFormatError: If LLM returns malformed JSON, invalid fields,
            or cites unknown passage IDs not present in the supplied EvidenceBundle.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if not plan.sub_questions:
        raise ValueError("QuestionPlan must contain at least one sub-question.")

    if not evidence.unique_passages:
        return DraftAnswer(
            answer="Insufficient evidence.",
            cited_passage_ids=[],
            is_partial=True,
            limitation_note="No candidate passages were retrieved to answer the question.",
        )

    messages = build_synthesizer_prompt(question.strip(), plan, evidence)
    response = llm.generate(
        messages=messages,
        temperature=0.0,
        response_schema=DraftAnswer,
    )

    try:
        payload: Any = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise LLMResponseFormatError(
            f"Synthesizer returned invalid JSON: {exc.msg}"
        ) from exc

    if not isinstance(payload, dict):
        raise LLMResponseFormatError(
            f"Synthesizer response must be a JSON object, got {type(payload).__name__}."
        )

    raw_answer = payload.get("answer")
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        raise LLMResponseFormatError(
            "Synthesizer response missing non-empty string 'answer'."
        )
    answer = raw_answer.strip()

    raw_pids = payload.get("cited_passage_ids", [])
    if not isinstance(raw_pids, list):
        raise LLMResponseFormatError(
            "Synthesizer response 'cited_passage_ids' must be a list."
        )

    supplied_ids = set(evidence.unique_passages.keys())
    cited_passage_ids: list[str] = []
    for pid in raw_pids:
        if not isinstance(pid, str):
            raise LLMResponseFormatError("Each cited_passage_id must be a string.")
        cleaned_pid = pid.strip()
        if not cleaned_pid:
            continue
        if cleaned_pid not in supplied_ids:
            raise LLMResponseFormatError(
                f"Synthesizer cited unknown passage_id {cleaned_pid!r} "
                "not present in EvidenceBundle."
            )
        if cleaned_pid not in cited_passage_ids:
            cited_passage_ids.append(cleaned_pid)

    # Validate any inline [Passage: <id>] tags in the answer text as well
    inline_pids = re.findall(r"\[Passage:\s*([^\]]+)\]", answer)
    for pid in inline_pids:
        cleaned_pid = pid.strip()
        if cleaned_pid not in supplied_ids:
            raise LLMResponseFormatError(
                f"Synthesizer cited unknown inline passage_id {cleaned_pid!r} "
                "not present in EvidenceBundle."
            )
        if cleaned_pid not in cited_passage_ids:
            cited_passage_ids.append(cleaned_pid)

    raw_partial = payload.get("is_partial", False)
    if not isinstance(raw_partial, bool):
        raise LLMResponseFormatError(
            "Synthesizer response 'is_partial' must be a boolean."
        )

    raw_limitation = payload.get("limitation_note")
    if raw_limitation is None:
        limitation_note: str | None = None
    elif isinstance(raw_limitation, str):
        cleaned_note = raw_limitation.strip()
        limitation_note = cleaned_note if cleaned_note else None
    else:
        raise LLMResponseFormatError(
            "Synthesizer response 'limitation_note' must be a string or null."
        )

    return DraftAnswer(
        answer=answer,
        cited_passage_ids=cited_passage_ids,
        is_partial=raw_partial,
        limitation_note=limitation_note,
    )
