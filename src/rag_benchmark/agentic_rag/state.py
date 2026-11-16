"""Agent state tracking and transition helpers (Milestone 13 Contract).

Authoritative contract: AGENTS.md Section 5 and Section 6 (M13).
Maintains full execution history, evidence bundle, round count, and structured traces.
"""

from __future__ import annotations

import time
from typing import Any

from rag_benchmark.schemas import (
    AgentState,
    DraftAnswer,
    EvidenceBundle,
    EvidenceCheckResult,
    QuestionPlan,
    TraceStep,
    VerificationResult,
)


def create_initial_agent_state(example_id: str, question: str) -> AgentState:
    """Initialize a clean AgentState for a new question execution."""
    return AgentState(
        example_id=example_id,
        original_question=question,
        evidence=EvidenceBundle(),
    )


def record_trace_step(
    state: AgentState,
    step_name: str,
    input_data: dict[str, Any],
    output_data: dict[str, Any],
    latency_ms: float | None = None,
) -> None:
    """Record an operational trace step into the agent state."""
    step = TraceStep(
        step_name=step_name,
        input_data=input_data,
        output_data=output_data,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        latency_ms=latency_ms,
    )
    state.trace_steps.append(step)
