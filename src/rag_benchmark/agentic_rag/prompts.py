"""Prompt builders for Agentic RAG reasoning components (Milestones 8-12 Contract).

Authoritative contract: AGENTS.md Section 6 (M8-M12) and Section 11.
Instructs LLM to return strictly structured JSON without hidden chain-of-thought.
"""

from __future__ import annotations

from rag_benchmark.schemas import (
    DraftAnswer,
    EvidenceBundle,
    QuestionPlan,
)

PLANNER_SYSTEM_PROMPT = """You are an expert question decomposition planner.
Analyze the user's question and determine whether it requires decomposition into sub-questions.
Classify the question type: lookup, multi_hop, comparison, aggregation, or other.
For lookup questions, keep exactly 1 sub-question equivalent to the original question.
For multi-hop/comparison questions, provide focused sub-questions (maximum {max_sub_questions}).
Respond strictly with valid JSON conforming to this schema:
{{
  "question_type": "lookup | multi_hop | comparison | aggregation | other",
  "sub_questions": ["sub-question 1", "..."],
  "reasoning_note": "Brief operational rationale"
}}
"""

EVIDENCE_CHECKER_SYSTEM_PROMPT = """You are an objective evidence assessment verifier.
Assess whether the retrieved candidate passages provide sufficient, factual evidence to answer each sub-question.
For each sub-question, assign a status: 'supported', 'insufficient', 'not_found', or 'conflicting'.
List any missing information needed to complete the answer.
Respond strictly with valid JSON conforming to this schema:
{{
  "assessments": [
    {{
      "sub_question": "...",
      "status": "supported | insufficient | not_found | conflicting",
      "retrieved_passage_ids": ["..."],
      "notes": "..."
    }}
  ],
  "missing_information": ["..."],
  "is_sufficient": true | false
}}
"""

QUERY_REWRITER_SYSTEM_PROMPT = """You are a targeted query rewriter for information retrieval.
Given the original question, missing information, and current evidence, generate targeted search queries to find the missing facts.
Do not retry already-supported sub-questions. Filter duplicate queries.
Respond strictly with valid JSON conforming to this schema:
{{
  "rewritten_queries": ["query 1", "..."],
  "rationale": "Brief operational explanation"
}}
"""

SYNTHESIZER_SYSTEM_PROMPT = """You are a precise answer synthesizer.
Answer the user's question using ONLY the provided retrieved passages.
Address all parts of the question and planned sub-questions.
Preserve entity identity and do not merge similarly named entities.
Cite the exact Passage IDs supporting each claim in brackets: [Passage: <id>].
If evidence is incomplete, provide a supported partial answer and explicitly note the limitations.
If the retrieved passages contain no relevant support, abstain by setting "answer" to "Insufficient evidence." and "is_partial" to true.
Respond strictly with valid JSON conforming to this schema:
{{
  "answer": "Synthesized answer with citations",
  "cited_passage_ids": ["..."],
  "is_partial": true | false,
  "limitation_note": "Description of missing facts or null"
}}
"""

VERIFIER_SYSTEM_PROMPT = """You are a rigorous answer verification judge.
Check the draft answer against the retrieved candidate passages.
Verify:
1. Every factual claim is directly supported by the cited passages.
2. All parts of the original question/sub-questions are answered.
3. Citations match provided Passage IDs.
4. No contradictory evidence exists.
Respond strictly with valid JSON conforming to this schema:
{{
  "status": "verified | needs_retrieval | cannot_verify",
  "unsupported_claims": ["..."],
  "missing_parts": ["..."],
  "contradictions": ["..."],
  "suggested_query": "Targeted query if needs_retrieval, else null",
  "notes": "Brief explanation"
}}
"""


def build_planner_prompt(question: str, max_sub_questions: int = 3) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": PLANNER_SYSTEM_PROMPT.format(max_sub_questions=max_sub_questions),
        },
        {"role": "user", "content": f"Question: {question}"},
    ]


def build_evidence_checker_prompt(
    question: str, plan: QuestionPlan, evidence: EvidenceBundle
) -> list[dict[str, str]]:
    evidence_blocks = []
    for sq, results in evidence.sub_question_results.items():
        res_str = "\n".join(
            f"  - [{r.passage.passage_id}] {r.passage.title}: {r.passage.text}"
            for r in results
        )
        evidence_blocks.append(f"Sub-question: {sq}\nPassages:\n{res_str or '  None'}")
    context = "\n\n".join(evidence_blocks)

    user_msg = (
        f"Original Question: {question}\n\n"
        f"Planned Sub-questions: {plan.sub_questions}\n\n"
        f"Retrieved Evidence:\n{context}\n\n"
        "Assess evidence sufficiency and identify any missing facts."
    )
    return [
        {"role": "system", "content": EVIDENCE_CHECKER_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def build_query_rewriter_prompt(
    question: str, missing_items: list[str], evidence: EvidenceBundle
) -> list[dict[str, str]]:
    known_entities = [p.title for p in evidence.unique_passages.values()]
    user_msg = (
        f"Original Question: {question}\n\n"
        f"Missing Information: {missing_items}\n\n"
        f"Known Entities from Current Evidence: {known_entities}\n\n"
        "Generate focused targeted search queries."
    )
    return [
        {"role": "system", "content": QUERY_REWRITER_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def build_synthesizer_prompt(
    question: str, plan: QuestionPlan, evidence: EvidenceBundle
) -> list[dict[str, str]]:
    passage_blocks = []
    for pid, p in evidence.unique_passages.items():
        passage_blocks.append(f"[Passage: {pid}]\nTitle: {p.title}\n{p.text}")
    context = "\n\n".join(passage_blocks) if passage_blocks else "No evidence retrieved."
    sub_questions_str = "\n".join(f"- {sq}" for sq in plan.sub_questions)

    user_msg = (
        f"Question: {question}\n\n"
        f"Question Type: {plan.question_type.value}\n"
        f"Planned Sub-questions:\n{sub_questions_str}\n\n"
        f"Retrieved Evidence:\n{context}\n\n"
        "Synthesize a concise answer citing supporting passage IDs."
    )
    return [
        {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def build_verifier_prompt(
    question: str, plan: QuestionPlan, draft: DraftAnswer, evidence: EvidenceBundle
) -> list[dict[str, str]]:
    passage_blocks = []
    for pid, p in evidence.unique_passages.items():
        passage_blocks.append(f"[Passage: {pid}]\nTitle: {p.title}\n{p.text}")
    context = "\n\n".join(passage_blocks) if passage_blocks else "No evidence retrieved."
    sub_questions_str = "\n".join(f"- {sq}" for sq in plan.sub_questions)

    user_msg = (
        f"Original Question: {question}\n\n"
        f"Question Type: {plan.question_type.value}\n"
        f"Planned Sub-questions:\n{sub_questions_str}\n\n"
        f"Draft Answer: {draft.answer}\n\n"
        f"Cited Passage IDs: {draft.cited_passage_ids}\n\n"
        f"Available Passages:\n{context}\n\n"
        "Verify factual claims, sub-question coverage, and citation validity."
    )
    return [
        {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
