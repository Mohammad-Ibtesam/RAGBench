"""Standard RAG pipeline implementation (Milestone 7 Contract).

Authoritative contract: AGENTS.md Section 6 (M7).
Executes single-pass question answering:
1. One retrieval call over candidate passages using original question (k=5).
2. One prompt construction step containing retrieved passages.
3. One LLM generation call to synthesize answer.
"""

from __future__ import annotations

import re
import time
from typing import Any

from rag_benchmark.llm.base import LLMClient
from rag_benchmark.retrieval.retriever import Retriever
from rag_benchmark.schemas import QuestionInput, RAGRunResult
from rag_benchmark.standard_rag.prompts import build_standard_rag_prompt


class StandardRAGPipeline:
    """Baseline Standard RAG pipeline adhering strictly to single-pass retrieval."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        k: int = 5,
        temperature: float = 0.0,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.temperature = temperature

    def run(self, question_input: QuestionInput) -> RAGRunResult:
        """Run single-pass Standard RAG on a single question input.

        Args:
            question_input: Clean runtime question container with candidate passages.

        Returns:
            RAGRunResult with final answer, cited passage IDs, trace, and metrics.
        """
        start_time = time.perf_counter()
        trace: dict[str, Any] = {
            "example_id": question_input.example_id,
            "system_name": "standard",
            "question": question_input.question,
        }

        try:
            # 1. Single retrieval call
            retrieval_start = time.perf_counter()
            retrieval_results = self.retriever.retrieve(
                question_input=question_input,
                query=question_input.question,
                k=self.k,
                round_number=1,
            )
            retrieval_latency = (time.perf_counter() - retrieval_start) * 1000.0

            retrieved_passages = [r.passage for r in retrieval_results]
            trace["retrieval"] = {
                "query": question_input.question,
                "k": self.k,
                "latency_ms": retrieval_latency,
                "results": [r.to_dict() for r in retrieval_results],
            }

            # 2. Build prompt
            messages = build_standard_rag_prompt(
                question=question_input.question,
                passages=retrieved_passages,
            )
            trace["prompt_messages"] = messages

            # 3. Single generation call
            llm_response = self.llm.generate(
                messages=messages,
                temperature=self.temperature,
            )
            trace["generation"] = llm_response.to_dict()

            # 4. Extract citations
            cited_ids = []
            for p in retrieved_passages:
                if p.passage_id in llm_response.text:
                    cited_ids.append(p.passage_id)
            if not cited_ids:
                # Fall back to regex pattern [Passage: <id>]
                found = re.findall(r"\[Passage:\s*([^\]]+)\]", llm_response.text)
                for pid in found:
                    cleaned_pid = pid.strip()
                    if any(p.passage_id == cleaned_pid for p in retrieved_passages):
                        if cleaned_pid not in cited_ids:
                            cited_ids.append(cleaned_pid)

            total_latency = (time.perf_counter() - start_time) * 1000.0
            metrics = {
                "latency_ms": total_latency,
                "retrieval_calls": 1,
                "llm_calls": 1,
                "unique_passages_retrieved": len(retrieved_passages),
                "prompt_tokens": llm_response.prompt_tokens,
                "completion_tokens": llm_response.completion_tokens,
                "total_tokens": llm_response.total_tokens,
            }

            return RAGRunResult(
                example_id=question_input.example_id,
                system_name="standard",
                answer=llm_response.text,
                source_passage_ids=cited_ids or [p.passage_id for p in retrieved_passages],
                trace=trace,
                metrics=metrics,
                error=None,
            )

        except Exception as exc:
            total_latency = (time.perf_counter() - start_time) * 1000.0
            return RAGRunResult(
                example_id=question_input.example_id,
                system_name="standard",
                answer="",
                source_passage_ids=[],
                trace=trace,
                metrics={"latency_ms": total_latency, "retrieval_calls": 1, "llm_calls": 0},
                error=str(exc),
            )
