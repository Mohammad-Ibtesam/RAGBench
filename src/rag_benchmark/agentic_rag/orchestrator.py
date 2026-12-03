"""Agentic RAG orchestrator: bounded loop coordination (Milestone 13 Contract).

Authoritative contract: AGENTS.md Section 6 (M13) and Section 3.2.
Coordinates planning, multi-query retrieval, evidence evaluation, bounded retry,
synthesis, and verification using plain readable Python functions without LangGraph.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from rag_benchmark.agentic_rag.evidence_checker import (
    check_evidence,
    retrieve_for_plan,
)
from rag_benchmark.agentic_rag.planner import plan_question
from rag_benchmark.agentic_rag.query_rewriter import rewrite_queries
from rag_benchmark.agentic_rag.state import (
    create_initial_agent_state,
    record_trace_step,
)
from rag_benchmark.agentic_rag.synthesizer import synthesize_answer
from rag_benchmark.agentic_rag.verifier import verify_answer
from rag_benchmark.llm.base import LLMClient, LLMError
from rag_benchmark.retrieval.retriever import Retriever
from rag_benchmark.schemas import (
    AgentState,
    DraftAnswer,
    EvidenceBundle,
    EvidenceCheckResult,
    LLMResponse,
    QuestionInput,
    QuestionPlan,
    RAGRunResult,
    VerificationResult,
    VerificationStatus,
)


class _LLMBudgetExhaustedError(LLMError):
    """Internal signal raised when max_llm_calls budget is reached."""


class _CountingLLMClient:
    """Thin LLMClient proxy that enforces max_llm_calls and tracks token usage."""

    def __init__(self, inner: LLMClient, max_llm_calls: int) -> None:
        self._inner = inner
        self._max_llm_calls = max_llm_calls
        self.call_count: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.has_token_counts: bool = False

    def remaining(self) -> int:
        return max(0, self._max_llm_calls - self.call_count)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        response_schema: type | dict[str, Any] | None = None,
    ) -> LLMResponse:
        if self.call_count >= self._max_llm_calls:
            raise _LLMBudgetExhaustedError(
                f"Agentic RAG LLM call budget ({self._max_llm_calls}) exhausted."
            )
        self.call_count += 1
        response = self._inner.generate(
            messages,
            temperature=temperature,
            response_schema=response_schema,
        )
        if response.prompt_tokens is not None:
            self.prompt_tokens += response.prompt_tokens
            self.has_token_counts = True
        if response.completion_tokens is not None:
            self.completion_tokens += response.completion_tokens
            self.has_token_counts = True
        return response


class AgenticRAGPipeline:
    """Orchestrates iterative, evidence-driven retrieval and verification."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        max_rounds: int = 3,
        max_sub_questions: int = 3,
        k: int = 5,
        max_llm_calls: int = 10,
        planner_fn: Callable[..., QuestionPlan] | None = None,
        retrieve_for_plan_fn: Callable[..., EvidenceBundle] | None = None,
        evidence_checker_fn: Callable[..., EvidenceCheckResult] | None = None,
        query_rewriter_fn: Callable[..., list[str]] | None = None,
        synthesizer_fn: Callable[..., DraftAnswer] | None = None,
        verifier_fn: Callable[..., VerificationResult] | None = None,
    ) -> None:
        if isinstance(max_rounds, bool) or max_rounds < 1:
            raise ValueError(f"max_rounds must be >= 1, got {max_rounds!r}.")
        if isinstance(max_sub_questions, bool) or max_sub_questions < 1:
            raise ValueError(
                f"max_sub_questions must be >= 1, got {max_sub_questions!r}."
            )
        if isinstance(k, bool) or k < 1:
            raise ValueError(f"k must be >= 1, got {k!r}.")
        if isinstance(max_llm_calls, bool) or max_llm_calls < 1:
            raise ValueError(f"max_llm_calls must be >= 1, got {max_llm_calls!r}.")

        self.retriever = retriever
        self.llm = llm
        self.max_rounds = max_rounds
        self.max_sub_questions = max_sub_questions
        self.k = k
        self.max_llm_calls = max_llm_calls

        # Track whether custom hooks were supplied (for accurate call accounting in wiring tests)
        self._has_custom_planner = planner_fn is not None
        self._has_custom_checker = evidence_checker_fn is not None
        self._has_custom_rewriter = query_rewriter_fn is not None
        self._has_custom_synthesizer = synthesizer_fn is not None
        self._has_custom_verifier = verifier_fn is not None

        # Pluggable step functions (default to module implementations)
        self._planner = planner_fn or plan_question
        self._retrieve_for_plan = retrieve_for_plan_fn or retrieve_for_plan
        self._check_evidence = evidence_checker_fn or check_evidence
        self._rewrite_queries = query_rewriter_fn or rewrite_queries
        self._synthesizer = synthesizer_fn or synthesize_answer
        self._verifier = verifier_fn or verify_answer

    def _finalize_answer(
        self,
        state: AgentState,
        draft: DraftAnswer,
        verification: VerificationResult | None,
    ) -> None:
        """Set final answer and citations, abstaining if claims are unsupported."""
        if verification is None:
            if draft.cited_passage_ids:
                state.final_answer = draft.answer
                state.cited_passage_ids = list(draft.cited_passage_ids)
            else:
                state.final_answer = "Insufficient evidence."
                state.cited_passage_ids = []
            return

        if verification.status == VerificationStatus.VERIFIED:
            state.final_answer = draft.answer
            state.cited_passage_ids = list(draft.cited_passage_ids)
            return

        # Retries exhausted or verification failed: return supported partial answer or abstain
        has_supported_partial = (
            bool(draft.cited_passage_ids)
            and not verification.unsupported_claims
            and not verification.contradictions
            and (
                draft.is_partial
                or verification.status == VerificationStatus.NEEDS_RETRIEVAL
            )
        )
        if has_supported_partial:
            state.final_answer = draft.answer
            state.cited_passage_ids = list(draft.cited_passage_ids)
        else:
            state.final_answer = "Insufficient evidence."
            state.cited_passage_ids = []

    def _select_recovery_queries(
        self,
        verification: VerificationResult,
        state: AgentState,
        counting_llm: _CountingLLMClient,
    ) -> tuple[list[str], int]:
        """Determine non-duplicate recovery queries requested by the verifier."""
        seen = {q.strip().lower() for q in state.query_history if q.strip()}
        candidates: list[str] = []

        if verification.suggested_query and verification.suggested_query.strip():
            q = verification.suggested_query.strip()
            if q.lower() not in seen:
                candidates.append(q)
                seen.add(q.lower())

        if not candidates and verification.missing_parts and counting_llm.remaining() > 0:
            before_calls = counting_llm.call_count
            rewritten = self._rewrite_queries(
                question=state.original_question,
                missing_items=verification.missing_parts,
                evidence=state.evidence,
                llm=counting_llm,
            )
            calls_used = counting_llm.call_count - before_calls
            if calls_used == 0 and self._has_custom_rewriter:
                calls_used = 1
            for q in rewritten:
                cleaned = q.strip()
                if cleaned and cleaned.lower() not in seen:
                    candidates.append(cleaned)
                    seen.add(cleaned.lower())
            return candidates, calls_used

        return candidates, 0

    def run(self, question_input: QuestionInput) -> RAGRunResult:
        """Execute the Agentic RAG workflow on question_input.

        Args:
            question_input: Clean runtime question container with candidate passages.

        Returns:
            RAGRunResult containing answer, citations, full trace, and metrics.
        """
        start_time = time.perf_counter()
        state = create_initial_agent_state(
            example_id=question_input.example_id,
            question=question_input.question,
        )
        counting_llm = _CountingLLMClient(self.llm, max_llm_calls=self.max_llm_calls)
        logical_llm_calls = 0
        retrieval_call_count = 0

        def _account_llm_call(before_count: int, is_custom_hook: bool) -> None:
            nonlocal logical_llm_calls
            delta = counting_llm.call_count - before_count
            if delta > 0:
                logical_llm_calls += delta
            elif is_custom_hook:
                logical_llm_calls += 1

        def _has_budget(needed: int = 1) -> bool:
            return (self.max_llm_calls - logical_llm_calls) >= needed

        try:
            # 1. Planning phase
            if not _has_budget(1):
                raise _LLMBudgetExhaustedError(
                    f"Agentic RAG LLM call budget ({self.max_llm_calls}) exhausted before planning."
                )
            step_start = time.perf_counter()
            before_calls = counting_llm.call_count
            plan = self._planner(
                question=question_input.question,
                llm=counting_llm,
                max_sub_questions=self.max_sub_questions,
            )
            _account_llm_call(before_calls, self._has_custom_planner)
            state.plan = plan
            record_trace_step(
                state,
                step_name="planning",
                input_data={"question": question_input.question},
                output_data=plan.to_dict(),
                latency_ms=(time.perf_counter() - step_start) * 1000.0,
            )

            # 2. Initial retrieval round
            step_start = time.perf_counter()
            state.retrieval_round = 1
            evidence = self._retrieve_for_plan(
                question_input=question_input,
                plan=plan,
                retriever=self.retriever,
                k=self.k,
                round_number=state.retrieval_round,
            )
            state.evidence = evidence
            for sq in plan.sub_questions:
                if sq not in state.query_history:
                    state.query_history.append(sq)
            retrieval_call_count = max(evidence.total_searches, len(plan.sub_questions))
            record_trace_step(
                state,
                step_name="initial_retrieval",
                input_data={"sub_questions": plan.sub_questions, "round": 1},
                output_data=evidence.to_dict(),
                latency_ms=(time.perf_counter() - step_start) * 1000.0,
            )

            # 3. Bounded iterative retrieval loop
            while state.retrieval_round < self.max_rounds:
                if not _has_budget(1):
                    break

                # Evidence check
                step_start = time.perf_counter()
                before_calls = counting_llm.call_count
                check_result = self._check_evidence(
                    question=question_input.question,
                    plan=plan,
                    evidence=state.evidence,
                    llm=counting_llm,
                )
                _account_llm_call(before_calls, self._has_custom_checker)
                state.evidence_check = check_result
                record_trace_step(
                    state,
                    step_name=f"evidence_check_round_{state.retrieval_round}",
                    input_data={"round": state.retrieval_round},
                    output_data=check_result.to_dict(),
                    latency_ms=(time.perf_counter() - step_start) * 1000.0,
                )

                if check_result.is_sufficient or not _has_budget(1):
                    break

                # Bounded targeted retry: rewrite queries
                step_start = time.perf_counter()
                before_calls = counting_llm.call_count
                new_queries = self._rewrite_queries(
                    question=question_input.question,
                    missing_items=check_result.missing_information,
                    evidence=state.evidence,
                    llm=counting_llm,
                )
                _account_llm_call(before_calls, self._has_custom_rewriter)

                prior_queries = {q.strip().lower() for q in state.query_history}
                filtered_queries: list[str] = []
                for query in new_queries:
                    cleaned = query.strip()
                    if cleaned and cleaned.lower() not in prior_queries:
                        prior_queries.add(cleaned.lower())
                        filtered_queries.append(cleaned)

                record_trace_step(
                    state,
                    step_name=f"query_rewrite_round_{state.retrieval_round}",
                    input_data={"missing_items": check_result.missing_information},
                    output_data={"rewritten_queries": filtered_queries},
                    latency_ms=(time.perf_counter() - step_start) * 1000.0,
                )

                if not filtered_queries:
                    break

                # Execute targeted retrieval
                state.retrieval_round += 1
                for query in filtered_queries:
                    results = self.retriever.retrieve(
                        question_input=question_input,
                        query=query,
                        k=self.k,
                        round_number=state.retrieval_round,
                    )
                    retrieval_call_count += 1
                    state.evidence.add_results(query, results)
                    state.query_history.append(query)

            # 4. Answer Synthesis (and bounded verifier recovery loop)
            draft: DraftAnswer | None = None
            verification: VerificationResult | None = None

            while True:
                if not _has_budget(1):
                    if draft is None:
                        draft = DraftAnswer(
                            answer="Insufficient evidence.",
                            cited_passage_ids=[],
                            is_partial=True,
                            limitation_note="LLM call budget exhausted before synthesis.",
                        )
                    break

                step_start = time.perf_counter()
                before_calls = counting_llm.call_count
                verification = None
                draft = self._synthesizer(
                    question=question_input.question,
                    plan=state.plan,
                    evidence=state.evidence,
                    llm=counting_llm,
                )
                _account_llm_call(before_calls, self._has_custom_synthesizer)
                state.draft_answer = draft
                record_trace_step(
                    state,
                    step_name="synthesis",
                    input_data={"question": question_input.question},
                    output_data=draft.to_dict(),
                    latency_ms=(time.perf_counter() - step_start) * 1000.0,
                )

                if not _has_budget(1):
                    break

                step_start = time.perf_counter()
                before_calls = counting_llm.call_count
                verification = self._verifier(
                    question=question_input.question,
                    plan=state.plan,
                    draft=draft,
                    evidence=state.evidence,
                    llm=counting_llm,
                )
                _account_llm_call(before_calls, self._has_custom_verifier)
                state.verification = verification
                record_trace_step(
                    state,
                    step_name="verification",
                    input_data={"draft_answer": draft.answer},
                    output_data=verification.to_dict(),
                    latency_ms=(time.perf_counter() - step_start) * 1000.0,
                )

                if verification.status != VerificationStatus.NEEDS_RETRIEVAL:
                    break
                if state.retrieval_round >= self.max_rounds or not _has_budget(1):
                    break

                recovery_queries, rewrite_calls = self._select_recovery_queries(
                    verification, state, counting_llm
                )
                logical_llm_calls += rewrite_calls
                if not recovery_queries:
                    break

                step_start = time.perf_counter()
                state.retrieval_round += 1
                for query in recovery_queries:
                    results = self.retriever.retrieve(
                        question_input=question_input,
                        query=query,
                        k=self.k,
                        round_number=state.retrieval_round,
                    )
                    retrieval_call_count += 1
                    state.evidence.add_results(query, results)
                    state.query_history.append(query)
                record_trace_step(
                    state,
                    step_name=f"verifier_recovery_round_{state.retrieval_round}",
                    input_data={"queries": recovery_queries},
                    output_data=state.evidence.to_dict(),
                    latency_ms=(time.perf_counter() - step_start) * 1000.0,
                )

                if not _has_budget(1):
                    break

            assert draft is not None
            self._finalize_answer(state, draft, verification)

            total_latency = (time.perf_counter() - start_time) * 1000.0
            metrics = {
                "latency_ms": total_latency,
                "retrieval_calls": retrieval_call_count,
                "llm_calls": logical_llm_calls,
                "retrieval_rounds": state.retrieval_round,
                "unique_passages_retrieved": len(state.evidence.unique_passages),
                "prompt_tokens": (
                    counting_llm.prompt_tokens if counting_llm.has_token_counts else None
                ),
                "completion_tokens": (
                    counting_llm.completion_tokens
                    if counting_llm.has_token_counts
                    else None
                ),
                "total_tokens": (
                    counting_llm.prompt_tokens + counting_llm.completion_tokens
                    if counting_llm.has_token_counts
                    else None
                ),
            }

            return RAGRunResult(
                example_id=question_input.example_id,
                system_name="agentic",
                answer=state.final_answer or "",
                source_passage_ids=state.cited_passage_ids,
                trace=state.to_dict(),
                metrics=metrics,
                error=None,
            )

        except Exception as exc:
            total_latency = (time.perf_counter() - start_time) * 1000.0
            state.errors.append(str(exc))
            return RAGRunResult(
                example_id=question_input.example_id,
                system_name="agentic",
                answer="",
                source_passage_ids=[],
                trace=state.to_dict(),
                metrics={
                    "latency_ms": total_latency,
                    "retrieval_calls": retrieval_call_count,
                    "llm_calls": logical_llm_calls,
                    "retrieval_rounds": state.retrieval_round,
                    "unique_passages_retrieved": len(state.evidence.unique_passages),
                    "prompt_tokens": (
                        counting_llm.prompt_tokens
                        if counting_llm.has_token_counts
                        else None
                    ),
                    "completion_tokens": (
                        counting_llm.completion_tokens
                        if counting_llm.has_token_counts
                        else None
                    ),
                    "total_tokens": (
                        counting_llm.prompt_tokens + counting_llm.completion_tokens
                        if counting_llm.has_token_counts
                        else None
                    ),
                },
                error=str(exc),
            )
