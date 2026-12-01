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
from rag_benchmark.llm.base import LLMClient
from rag_benchmark.retrieval.retriever import Retriever
from rag_benchmark.schemas import (
    AgentState,
    DraftAnswer,
    EvidenceBundle,
    EvidenceCheckResult,
    QuestionInput,
    QuestionPlan,
    RAGRunResult,
    VerificationResult,
    VerificationStatus,
)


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
        self.retriever = retriever
        self.llm = llm
        self.max_rounds = max_rounds
        self.max_sub_questions = max_sub_questions
        self.k = k
        self.max_llm_calls = max_llm_calls

        # Pluggable step functions (default to module implementations)
        self._planner = planner_fn or plan_question
        self._retrieve_for_plan = retrieve_for_plan_fn or retrieve_for_plan
        self._check_evidence = evidence_checker_fn or check_evidence
        self._rewrite_queries = query_rewriter_fn or rewrite_queries
        self._synthesizer = synthesizer_fn or synthesize_answer
        self._verifier = verifier_fn or verify_answer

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
        llm_call_count = 0
        retrieval_call_count = 0

        try:
            # 1. Planning phase
            step_start = time.perf_counter()
            plan = self._planner(
                question=question_input.question,
                llm=self.llm,
                max_sub_questions=self.max_sub_questions,
            )
            state.plan = plan
            llm_call_count += 1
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
            retrieval_call_count += len(plan.sub_questions)
            record_trace_step(
                state,
                step_name="initial_retrieval",
                input_data={"sub_questions": plan.sub_questions, "round": 1},
                output_data=evidence.to_dict(),
                latency_ms=(time.perf_counter() - step_start) * 1000.0,
            )

            # 3. Bounded iterative retrieval loop
            while state.retrieval_round < self.max_rounds:
                # Evidence check
                step_start = time.perf_counter()
                check_result = self._check_evidence(
                    question=question_input.question,
                    plan=plan,
                    evidence=state.evidence,
                    llm=self.llm,
                )
                state.evidence_check = check_result
                llm_call_count += 1
                record_trace_step(
                    state,
                    step_name=f"evidence_check_round_{state.retrieval_round}",
                    input_data={"round": state.retrieval_round},
                    output_data=check_result.to_dict(),
                    latency_ms=(time.perf_counter() - step_start) * 1000.0,
                )

                if check_result.is_sufficient:
                    break

                # Bounded targeted retry: rewrite queries
                step_start = time.perf_counter()
                new_queries = self._rewrite_queries(
                    question=question_input.question,
                    missing_items=check_result.missing_information,
                    evidence=state.evidence,
                    llm=self.llm,
                )
                llm_call_count += 1
                record_trace_step(
                    state,
                    step_name=f"query_rewrite_round_{state.retrieval_round}",
                    input_data={"missing_items": check_result.missing_information},
                    output_data={"rewritten_queries": new_queries},
                    latency_ms=(time.perf_counter() - step_start) * 1000.0,
                )

                if not new_queries:
                    break

                # Execute targeted retrieval
                state.retrieval_round += 1
                for query in new_queries:
                    results = self.retriever.retrieve(
                        question_input=question_input,
                        query=query,
                        k=self.k,
                        round_number=state.retrieval_round,
                    )
                    retrieval_call_count += 1
                    state.evidence.add_results(query, results)
                    state.query_history.append(query)

            # 4. Answer Synthesis
            step_start = time.perf_counter()
            draft = self._synthesizer(
                question=question_input.question,
                plan=state.plan,
                evidence=state.evidence,
                llm=self.llm,
            )
            state.draft_answer = draft
            llm_call_count += 1
            record_trace_step(
                state,
                step_name="synthesis",
                input_data={"question": question_input.question},
                output_data=draft.to_dict(),
                latency_ms=(time.perf_counter() - step_start) * 1000.0,
            )

            # 5. Answer Verification
            step_start = time.perf_counter()
            verification = self._verifier(
                question=question_input.question,
                plan=state.plan,
                draft=draft,
                evidence=state.evidence,
                llm=self.llm,
            )
            state.verification = verification
            llm_call_count += 1
            record_trace_step(
                state,
                step_name="verification",
                input_data={"draft_answer": draft.answer},
                output_data=verification.to_dict(),
                latency_ms=(time.perf_counter() - step_start) * 1000.0,
            )

            state.final_answer = draft.answer
            state.cited_passage_ids = draft.cited_passage_ids

            total_latency = (time.perf_counter() - start_time) * 1000.0
            metrics = {
                "latency_ms": total_latency,
                "retrieval_calls": retrieval_call_count,
                "llm_calls": llm_call_count,
                "retrieval_rounds": state.retrieval_round,
                "unique_passages_retrieved": len(state.evidence.unique_passages),
            }

            return RAGRunResult(
                example_id=question_input.example_id,
                system_name="agentic",
                answer=state.final_answer,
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
                    "llm_calls": llm_call_count,
                },
                error=str(exc),
            )
