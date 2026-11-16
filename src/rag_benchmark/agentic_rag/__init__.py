"""Agentic RAG pipeline: iterative planning, retrieval, evidence verification, and synthesis."""

from rag_benchmark.agentic_rag.evidence_checker import (
    check_evidence,
    retrieve_for_plan,
)
from rag_benchmark.agentic_rag.orchestrator import AgenticRAGPipeline
from rag_benchmark.agentic_rag.planner import plan_question
from rag_benchmark.agentic_rag.query_rewriter import rewrite_queries
from rag_benchmark.agentic_rag.state import AgentState
from rag_benchmark.agentic_rag.synthesizer import synthesize_answer
from rag_benchmark.agentic_rag.verifier import verify_answer

__all__ = [
    "AgentState",
    "plan_question",
    "retrieve_for_plan",
    "check_evidence",
    "rewrite_queries",
    "synthesize_answer",
    "verify_answer",
    "AgenticRAGPipeline",
]
