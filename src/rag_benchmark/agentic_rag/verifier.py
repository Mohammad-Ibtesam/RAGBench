"""Answer verifier: factual consistency and citation audit (Milestone 12 Contract).

Authoritative contract: AGENTS.md Section 6 (M12) and Section 11.
Verifies that factual claims in draft answer are strictly supported by retrieved passages,
verifies citation validity against known passage IDs, checks sub-question coverage,
and surfaces contradictions or gaps without using confidence thresholds.
"""

from __future__ import annotations

import json
import re
from typing import Any

from rag_benchmark.agentic_rag.prompts import build_verifier_prompt
from rag_benchmark.llm.base import LLMClient, LLMResponseFormatError
from rag_benchmark.schemas import (
    DraftAnswer,
    EvidenceBundle,
    QuestionPlan,
    VerificationResult,
    VerificationStatus,
)


def _clean_string_list(raw: Any, field_name: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise LLMResponseFormatError(
            f"Verifier response '{field_name}' must be a list."
        )
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise LLMResponseFormatError(
                f"Each entry in '{field_name}' must be a string."
            )
        text = item.strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def _find_unknown_citations(
    draft: DraftAnswer, supplied_ids: set[str]
) -> list[str]:
    unknown: list[str] = []
    candidates = list(draft.cited_passage_ids)
    candidates.extend(re.findall(r"\[Passage:\s*([^\]]+)\]", draft.answer))
    for pid in candidates:
        cleaned = pid.strip()
        if cleaned and cleaned not in supplied_ids and cleaned not in unknown:
            unknown.append(cleaned)
    return unknown


def verify_answer(
    question: str,
    plan: QuestionPlan,
    draft: DraftAnswer,
    evidence: EvidenceBundle,
    llm: LLMClient,
) -> VerificationResult:
    """Verify factual claims in draft answer against retrieved evidence.

    Args:
        question: Original question.
        plan: QuestionPlan.
        draft: Generated DraftAnswer.
        evidence: Aggregated EvidenceBundle.
        llm: Language model client.

    Returns:
        VerificationResult with status (verified, needs_retrieval, cannot_verify).

    Raises:
        ValueError: If question, plan sub-questions, or draft answer is empty.
        LLMResponseFormatError: If LLM returns invalid JSON or malformed fields.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if not plan.sub_questions:
        raise ValueError("QuestionPlan must contain at least one sub-question.")
    if not draft.answer or not draft.answer.strip():
        raise ValueError("DraftAnswer.answer cannot be empty.")

    supplied_ids = set(evidence.unique_passages.keys())
    unknown_citations = _find_unknown_citations(draft, supplied_ids)
    if unknown_citations:
        return VerificationResult(
            status=VerificationStatus.CANNOT_VERIFY,
            unsupported_claims=[
                f"Unknown cited passage_id: {pid}" for pid in unknown_citations
            ],
            missing_parts=[],
            contradictions=[],
            suggested_query=None,
            notes="Draft answer cites passage ID(s) not present in retrieved evidence.",
        )

    if not evidence.unique_passages:
        return VerificationResult(
            status=VerificationStatus.CANNOT_VERIFY,
            unsupported_claims=["No retrieved passages available to verify claims."],
            missing_parts=list(plan.sub_questions),
            contradictions=[],
            suggested_query=None,
            notes="Cannot verify draft answer without retrieved candidate passages.",
        )

    messages = build_verifier_prompt(question.strip(), plan, draft, evidence)
    response = llm.generate(
        messages=messages,
        temperature=0.0,
        response_schema=VerificationResult,
    )

    try:
        payload: Any = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise LLMResponseFormatError(
            f"Verifier returned invalid JSON: {exc.msg}"
        ) from exc

    if not isinstance(payload, dict):
        raise LLMResponseFormatError(
            f"Verifier response must be a JSON object, got {type(payload).__name__}."
        )

    raw_status = payload.get("status")
    if not isinstance(raw_status, str):
        raise LLMResponseFormatError("Verifier response missing string 'status'.")
    try:
        status = VerificationStatus(raw_status.strip().lower())
    except ValueError as exc:
        raise LLMResponseFormatError(
            f"Invalid verification status {raw_status!r}."
        ) from exc

    unsupported_claims = _clean_string_list(
        payload.get("unsupported_claims", []), "unsupported_claims"
    )
    missing_parts = _clean_string_list(
        payload.get("missing_parts", []), "missing_parts"
    )
    contradictions = _clean_string_list(
        payload.get("contradictions", []), "contradictions"
    )

    raw_query = payload.get("suggested_query")
    if raw_query is None:
        suggested_query: str | None = None
    elif isinstance(raw_query, str):
        cleaned_query = raw_query.strip()
        suggested_query = cleaned_query if cleaned_query else None
    else:
        raise LLMResponseFormatError(
            "Verifier response 'suggested_query' must be a string or null."
        )

    raw_notes = payload.get("notes", "")
    if raw_notes is None:
        notes = ""
    elif isinstance(raw_notes, str):
        notes = raw_notes.strip()
    else:
        raise LLMResponseFormatError("Verifier response 'notes' must be a string.")

    # Enforce consistency: never allow VERIFIED when claims, parts, or conflicts remain
    if status == VerificationStatus.VERIFIED and (
        unsupported_claims or missing_parts or contradictions
    ):
        if missing_parts and suggested_query and not unsupported_claims and not contradictions:
            status = VerificationStatus.NEEDS_RETRIEVAL
        else:
            status = VerificationStatus.CANNOT_VERIFY

    if status == VerificationStatus.VERIFIED:
        suggested_query = None

    return VerificationResult(
        status=status,
        unsupported_claims=unsupported_claims,
        missing_parts=missing_parts,
        contradictions=contradictions,
        suggested_query=suggested_query,
        notes=notes,
    )
