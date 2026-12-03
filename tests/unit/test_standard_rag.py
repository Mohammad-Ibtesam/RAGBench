"""Unit tests for Standard RAG pipeline and prompts (Milestone 7)."""

from __future__ import annotations

import pytest

from rag_benchmark.ingestion.hotpotqa import to_question_input
from rag_benchmark.llm.base import LLMError
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.retrieval.retriever import FakeRetriever
from rag_benchmark.schemas import BenchmarkExample, Passage, QuestionInput
from rag_benchmark.standard_rag.pipeline import StandardRAGPipeline
from rag_benchmark.standard_rag.prompts import build_standard_rag_prompt


def _make_passages(example_id: str = "ex-1", count: int = 3) -> list[Passage]:
    return [
        Passage(
            passage_id=f"{example_id}_p{i}",
            example_id=example_id,
            title=f"Article {i}",
            text=f"Article {i}\nFact number {i}.",
            sentence_indices=[0],
        )
        for i in range(count)
    ]


@pytest.mark.unit
def test_build_standard_rag_prompt_formats_only_supplied_passages() -> None:
    passages = _make_passages(count=2)
    messages = build_standard_rag_prompt("What is fact 0?", passages)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "Insufficient evidence." in messages[0]["content"]
    user_msg = messages[1]["content"]
    assert "[Passage: ex-1_p0]" in user_msg
    assert "[Passage: ex-1_p1]" in user_msg
    assert "What is fact 0?" in user_msg


@pytest.mark.unit
def test_standard_rag_single_retrieval_and_generation_call() -> None:
    passages = _make_passages(count=7)
    q_input = QuestionInput(example_id="ex-1", question="Which fact?", passages=passages)
    retriever = FakeRetriever()
    llm = FakeLLMClient(canned_responses=["The answer is Fact 1 [Passage: ex-1_p1]."])

    pipeline = StandardRAGPipeline(retriever=retriever, llm=llm, k=5, temperature=0.0)
    result = pipeline.run(q_input)

    assert result.error is None
    assert result.system_name == "standard"
    assert result.metrics["retrieval_calls"] == 1
    assert result.metrics["llm_calls"] == 1
    assert result.metrics["unique_passages_retrieved"] == 5
    assert len(retriever.call_history) == 1
    assert retriever.call_history[0]["k"] == 5
    assert len(llm.call_history) == 1
    assert llm.call_history[0]["temperature"] == 0.0

    # Only the 5 retrieved passages should appear in the prompt (not p5 or p6)
    prompt_user = result.trace["prompt_messages"][1]["content"]
    assert "ex-1_p0" in prompt_user
    assert "ex-1_p4" in prompt_user
    assert "ex-1_p5" not in prompt_user
    assert "ex-1_p6" not in prompt_user
    assert result.source_passage_ids == ["ex-1_p1"]


@pytest.mark.unit
def test_standard_rag_no_gold_labels_reach_prompt() -> None:
    passages = _make_passages(example_id="ex-gold", count=2)
    example = BenchmarkExample(
        example_id="ex-gold",
        question="Who won?",
        passages=passages,
        gold_answers=["SECRET_GOLD_ANSWER"],
        supporting_document_ids=["ex-gold_p0"],
    )
    q_input = to_question_input(example)
    llm = FakeLLMClient(canned_responses=["Answer [Passage: ex-gold_p0]."])
    pipeline = StandardRAGPipeline(retriever=FakeRetriever(), llm=llm)

    result = pipeline.run(q_input)
    serialized_prompt = str(result.trace["prompt_messages"])
    assert "SECRET_GOLD_ANSWER" not in serialized_prompt
    assert "supporting_facts" not in serialized_prompt


@pytest.mark.unit
def test_standard_rag_empty_retrieval_behavior() -> None:
    q_input = QuestionInput(example_id="ex-empty", question="Anything?", passages=[])
    llm = FakeLLMClient(canned_responses=["Insufficient evidence."])
    pipeline = StandardRAGPipeline(retriever=FakeRetriever(), llm=llm)

    result = pipeline.run(q_input)
    assert result.error is None
    assert result.answer == "Insufficient evidence."
    assert result.metrics["unique_passages_retrieved"] == 0
    assert result.source_passage_ids == []
    assert "No passages retrieved." in result.trace["prompt_messages"][1]["content"]


@pytest.mark.unit
def test_standard_rag_provider_failure_returns_error_result() -> None:
    class _FailingLLM(FakeLLMClient):
        def generate(self, messages, *, temperature=0.0, response_schema=None):
            raise LLMError("Ollama service unavailable")

    q_input = QuestionInput(
        example_id="ex-err",
        question="What happened?",
        passages=_make_passages(example_id="ex-err", count=2),
    )
    pipeline = StandardRAGPipeline(retriever=FakeRetriever(), llm=_FailingLLM())
    result = pipeline.run(q_input)

    assert result.error == "Ollama service unavailable"
    assert result.answer == ""
    assert result.source_passage_ids == []
    assert result.metrics["retrieval_calls"] == 1
    assert result.metrics["llm_calls"] == 0
