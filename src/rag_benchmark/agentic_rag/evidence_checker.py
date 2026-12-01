"""Evidence retrieval and sufficiency checking (Milestone 9 Contract).

Authoritative contract: AGENTS.md Section 6 (M9).
Executes retrieval for planned sub-questions, aggregates and deduplicates passages,
and evaluates whether retrieved text factually supports each information need.
"""

from __future__ import annotations

import json
from typing import Any

from rag_benchmark.agentic_rag.prompts import build_evidence_checker_prompt
from rag_benchmark.llm.base import LLMClient, LLMResponseFormatError
from rag_benchmark.retrieval.retriever import Retriever
from rag_benchmark.schemas import (
    EvidenceBundle,
    EvidenceCheckResult,
    EvidenceStatus,
    QuestionInput,
    QuestionPlan,
    SubQuestionEvidence,
)


def retrieve_for_plan(
    question_input: QuestionInput,
    plan: QuestionPlan,
    retriever: Retriever,
    k: int = 5,
    round_number: int = 1,
) -> EvidenceBundle:
    """Retrieve candidate passages for each sub-question in the plan.

    Args:
        question_input: Runtime question container.
        plan: Decomposed sub-questions plan.
        retriever: Passage retriever instance.
        k: Maximum passages per sub-question.
        round_number: Current retrieval round.

    Returns:
        EvidenceBundle containing grouped results and deduplicated passages.

    Raises:
        ValueError: If plan has no sub-questions, k <= 0, or round_number < 1.
    """
    if not plan.sub_questions:
        raise ValueError("QuestionPlan must contain at least one sub-question.")
    if isinstance(k, bool) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    if isinstance(round_number, bool) or round_number < 1:
        raise ValueError(f"round_number must be >= 1, got {round_number!r}.")

    bundle = EvidenceBundle()
    for sub_question in plan.sub_questions:
        results = retriever.retrieve(
            question_input=question_input,
            query=sub_question,
            k=k,
            round_number=round_number,
        )
        bundle.add_results(sub_question, results)
    return bundle


def check_evidence(
    question: str,
    plan: QuestionPlan,
    evidence: EvidenceBundle,
    llm: LLMClient,
) -> EvidenceCheckResult:
    """Assess whether retrieved evidence factually supports all planned sub-questions.

    Args:
        question: Original user question.
        plan: QuestionPlan.
        evidence: Current EvidenceBundle.
        llm: Language model client.

    Returns:
        EvidenceCheckResult containing per-sub-question statuses and missing information.

    Raises:
        ValueError: If question is empty.
        LLMResponseFormatError: If LLM returns invalid JSON, unknown statuses,
            or unknown passage IDs not present in the supplied EvidenceBundle.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not evidence.unique_passages:
        assessments = [
            SubQuestionEvidence(
                sub_question=sq,
                status=EvidenceStatus.NOT_FOUND,
                retrieved_passage_ids=[],
                notes="No candidate passages were retrieved.",
            )
            for sq in plan.sub_questions
        ]
        return EvidenceCheckResult(
            assessments=assessments,
            missing_information=list(plan.sub_questions),
            is_sufficient=False,
        )

    messages = build_evidence_checker_prompt(question.strip(), plan, evidence)
    response = llm.generate(
        messages=messages,
        temperature=0.0,
        response_schema=EvidenceCheckResult,
    )

    try:
        payload: Any = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise LLMResponseFormatError(
            f"Evidence checker returned invalid JSON: {exc.msg}"
        ) from exc

    if not isinstance(payload, dict):
        raise LLMResponseFormatError(
            f"Evidence checker response must be a JSON object, got {type(payload).__name__}."
        )

    raw_assessments = payload.get("assessments")
    if not isinstance(raw_assessments, list) or not raw_assessments:
        raise LLMResponseFormatError(
            "Evidence checker response 'assessments' must be a non-empty list."
        )

    supplied_ids = set(evidence.unique_passages.keys())
    assessments: list[SubQuestionEvidence] = []

    for item in raw_assessments:
        if not isinstance(item, dict):
            raise LLMResponseFormatError("Each assessment must be a JSON object.")

        sub_q = item.get("sub_question")
        if not isinstance(sub_q, str) or not sub_q.strip():
            raise LLMResponseFormatError("Assessment missing non-empty 'sub_question'.")

        raw_status = item.get("status")
        if not isinstance(raw_status, str):
            raise LLMResponseFormatError("Assessment missing string 'status'.")
        try:
            status = EvidenceStatus(raw_status.strip().lower())
        except ValueError as exc:
            raise LLMResponseFormatError(f"Invalid evidence status {raw_status!r}.") from exc

        raw_pids = item.get("retrieved_passage_ids", [])
        if not isinstance(raw_pids, list):
            raise LLMResponseFormatError("Assessment 'retrieved_passage_ids' must be a list.")

        passage_ids: list[str] = []
        for pid in raw_pids:
            if not isinstance(pid, str):
                raise LLMResponseFormatError("Each retrieved_passage_id must be a string.")
            cleaned_pid = pid.strip()
            if cleaned_pid not in supplied_ids:
                raise LLMResponseFormatError(
                    f"Evidence checker referenced unknown passage_id {cleaned_pid!r} "
                    "not present in EvidenceBundle."
                )
            if cleaned_pid not in passage_ids:
                passage_ids.append(cleaned_pid)

        raw_notes = item.get("notes", "")
        if raw_notes is None:
            notes = ""
        elif isinstance(raw_notes, str):
            notes = raw_notes.strip()
        else:
            raise LLMResponseFormatError("Assessment 'notes' must be a string.")

        assessments.append(
            SubQuestionEvidence(
                sub_question=sub_q.strip(),
                status=status,
                retrieved_passage_ids=passage_ids,
                notes=notes,
            )
        )

    raw_missing = payload.get("missing_information", [])
    if not isinstance(raw_missing, list):
        raise LLMResponseFormatError("'missing_information' must be a list.")
    missing_information: list[str] = []
    for entry in raw_missing:
        if not isinstance(entry, str):
            raise LLMResponseFormatError("Each missing_information entry must be a string.")
        cleaned = entry.strip()
        if cleaned and cleaned not in missing_information:
            missing_information.append(cleaned)

    raw_sufficient = payload.get("is_sufficient")
    if not isinstance(raw_sufficient, bool):
        raise LLMResponseFormatError("'is_sufficient' must be a boolean.")

    all_supported = all(a.status == EvidenceStatus.SUPPORTED for a in assessments)
    is_sufficient = raw_sufficient and all_supported and not missing_information

    return EvidenceCheckResult(
        assessments=assessments,
        missing_information=missing_information,
        is_sufficient=is_sufficient,
    )
