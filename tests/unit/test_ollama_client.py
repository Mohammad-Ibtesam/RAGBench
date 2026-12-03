"""Unit tests for the local Ollama adapter."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from rag_benchmark.llm.base import (
    LLMClient,
    LLMError,
    LLMResponseFormatError,
    LLMTimeoutError,
)
from rag_benchmark.llm.ollama_client import OllamaClient


def _response(
    content: str = "Test answer.",
    model: str = "gemma4:12b",
) -> SimpleNamespace:
    return SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {
            "model": model,
            "message": {"content": content},
            "done_reason": "stop",
            "prompt_eval_count": 12,
            "eval_count": 4,
            "total_duration": 123456,
        },
    )


@pytest.mark.unit
def test_ollama_client_defaults_and_protocol_conformance() -> None:
    client = OllamaClient()
    assert isinstance(client, LLMClient)
    assert client.model == "gemma4:12b"
    assert client.base_url == "http://localhost:11434"
    assert "gemma4:12b" in repr(client)


@pytest.mark.unit
def test_generate_sends_local_chat_request_and_captures_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_post(url: str, *, json: dict[str, object], timeout: float) -> SimpleNamespace:
        calls.append({"url": url, "json": json, "timeout": timeout})
        return _response()

    monkeypatch.setattr("rag_benchmark.llm.ollama_client.httpx.post", fake_post)
    client = OllamaClient()
    result = client.generate(
        [{"role": "user", "content": "Hi"}],
        temperature=0.25,
    )

    assert result.text == "Test answer."
    assert result.model == "gemma4:12b"
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 4
    assert result.total_tokens == 16
    assert result.provider_metadata["finish_reason"] == "stop"
    assert calls == [
        {
            "url": "http://localhost:11434/api/chat",
            "json": {
                "model": "gemma4:12b",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": False,
                "options": {"temperature": 0.25},
            },
            "timeout": 60.0,
        }
    ]


@pytest.mark.unit
def test_generate_requests_json_format_and_rejects_malformed_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: dict[str, object] = {}

    def fake_post(_url: str, *, json: dict[str, object], timeout: float) -> SimpleNamespace:
        sent.update(json)
        return _response(content="not JSON")

    monkeypatch.setattr("rag_benchmark.llm.ollama_client.httpx.post", fake_post)
    with pytest.raises(LLMResponseFormatError, match="non-JSON"):
        OllamaClient().generate(
            [{"role": "user", "content": "JSON"}],
            response_schema=dict,
        )
    assert sent["format"] == "json"


@pytest.mark.unit
def test_generate_retries_timeouts_and_reports_missing_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def timeout_then_fail(*_args: object, **_kwargs: object) -> None:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("request timed out")

    monkeypatch.setattr("rag_benchmark.llm.ollama_client.httpx.post", timeout_then_fail)
    monkeypatch.setattr("rag_benchmark.llm.ollama_client.time.sleep", lambda _: None)
    with pytest.raises(LLMTimeoutError, match="timed out"):
        OllamaClient(max_retries=2).generate([{"role": "user", "content": "Hi"}])
    assert calls == 2

    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    response = httpx.Response(
        404,
        json={"error": "model 'gemma4:12b' not found"},
        request=request,
    )
    monkeypatch.setattr(
        "rag_benchmark.llm.ollama_client.httpx.post",
        lambda *_args, **_kwargs: response,
    )
    with pytest.raises(LLMError, match="ollama pull gemma4:12b"):
        OllamaClient().generate([{"role": "user", "content": "Hi"}])


@pytest.mark.unit
def test_generate_rejects_empty_messages() -> None:
    with pytest.raises(LLMError, match="non-empty"):
        OllamaClient().generate([])


@pytest.mark.unit
def test_generate_reports_unavailable_ollama_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_connect(*_args: object, **_kwargs: object) -> None:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("rag_benchmark.llm.ollama_client.httpx.post", fail_connect)
    with pytest.raises(LLMError, match="Make sure Ollama is running"):
        OllamaClient().generate([{"role": "user", "content": "Hi"}])
