"""Unit tests for Query Rewriter (Milestone 10)."""

from __future__ import annotations

import pytest

from rag_benchmark.agentic_rag.query_rewriter import rewrite_queries
from rag_benchmark.llm.base import LLMResponseFormatError
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.retrieval.retriever import FakeRetriever
from rag_benchmark.schemas import EvidenceBundle, Passage, QuestionInput, RetrievalResult


def _bundle_with_prior_query(prior_query: str = "Who directed Inception?") -> EvidenceBundle:
    bundle = EvidenceBundle()
    passage = Passage(
        passage_id="ex1_p0",
        example_id="ex1",
        title="Christopher Nolan",
        text="Christopher Nolan directed Inception in 2010.",
        sentence_indices=[0],
    )
    bundle.add_results(
        prior_query,
        [
            RetrievalResult(
                passage=passage,
                score=0.95,
                rank=1,
                query=prior_query,
                retrieval_round=1,
            )
        ],
    )
    return bundle


@pytest.mark.unit
def test_rewrite_queries_generates_focused_queries_using_known_entities() -> None:
    bundle = _bundle_with_prior_query("Who directed Inception?")
    llm = FakeLLMClient(
        canned_responses=[
            {
                "rewritten_queries": ["Where was Christopher Nolan born?"],
                "rationale": "Use intermediate entity Christopher Nolan.",
            }
        ]
    )

    queries = rewrite_queries(
        question="Where was the director of Inception born?",
        missing_items=["Birthplace of director"],
        evidence=bundle,
        llm=llm,
    )

    assert queries == ["Where was Christopher Nolan born?"]
    assert len(llm.call_history) == 1
    prompt_text = str(llm.call_history[0]["messages"])
    assert "Christopher Nolan" in prompt_text
    assert "Birthplace of director" in prompt_text


@pytest.mark.unit
def test_rewrite_queries_filters_empty_duplicates_and_prior_queries() -> None:
    bundle = _bundle_with_prior_query("Who directed Inception?")
    llm = FakeLLMClient(
        canned_responses=[
            {
                "rewritten_queries": [
                    "   ",
                    "who directed inception?",
                    "Christopher Nolan birthplace",
                    "christopher nolan birthplace",
                    "Christopher Nolan nationality",
                ],
                "rationale": "Filter duplicates.",
            }
        ]
    )

    queries = rewrite_queries(
        question="Where was the director of Inception born?",
        missing_items=["Birthplace of Christopher Nolan"],
        evidence=bundle,
        llm=llm,
    )

    assert queries == ["Christopher Nolan birthplace", "Christopher Nolan nationality"]


@pytest.mark.unit
def test_rewrite_queries_skips_llm_when_no_missing_items() -> None:
    bundle = _bundle_with_prior_query()
    llm = FakeLLMClient()

    assert rewrite_queries("Who directed Inception?", [], bundle, llm) == []
    assert rewrite_queries("Who directed Inception?", ["  "], bundle, llm) == []
    assert len(llm.call_history) == 0


@pytest.mark.unit
def test_rewrite_queries_synthetic_retry_recovery_flow() -> None:
    """Demonstrates first-search-misses / rewritten-search-finds using fakes."""
    passages = [
        Passage(
            passage_id="ex1_p0",
            example_id="ex1",
            title="Inception",
            text="Inception is a 2010 film directed by Christopher Nolan.",
            sentence_indices=[0],
        ),
        Passage(
            passage_id="ex1_p1",
            example_id="ex1",
            title="Christopher Nolan",
            text="Christopher Nolan was born in Westminster, London.",
            sentence_indices=[0],
        ),
    ]
    q_input = QuestionInput(
        example_id="ex1",
        question="Where was the director of Inception born?",
        passages=passages,
    )
    retriever = FakeRetriever()

    # Round 1: initial search only gets p0
    round1_results = retriever.retrieve(q_input, query="Inception director birthplace", k=1, round_number=1)
    bundle = EvidenceBundle()
    bundle.add_results("Inception director birthplace", round1_results)

    # Rewrite missing fact into targeted query
    llm = FakeLLMClient(
        canned_responses=[
            {
                "rewritten_queries": ["Christopher Nolan birthplace"],
                "rationale": "Target Nolan directly.",
            }
        ]
    )
    retry_queries = rewrite_queries(q_input.question, ["Christopher Nolan birthplace"], bundle, llm)
    assert retry_queries == ["Christopher Nolan birthplace"]

    # Round 2 retrieval with rewritten query finds p1
    round2_results = retriever.retrieve(q_input, query=retry_queries[0], k=2, round_number=2)
    bundle.add_results(retry_queries[0], round2_results)
    assert "ex1_p1" in bundle.unique_passages


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_response",
    [
        "not json",
        "[]",
        {"rewritten_queries": "not-a-list"},
        {"rewritten_queries": [123]},
    ],
)
def test_rewrite_queries_rejects_malformed_output(bad_response: object) -> None:
    bundle = _bundle_with_prior_query()
    llm = FakeLLMClient(canned_responses=[bad_response])  # type: ignore[list-item]
    with pytest.raises(LLMResponseFormatError):
        rewrite_queries("Valid question?", ["Missing fact"], bundle, llm)

