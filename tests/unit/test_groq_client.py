"""Unit tests for GroqClient adapter (Milestone 6)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rag_benchmark.llm.base import (
    LLMAuthenticationError,
    LLMClient,
    LLMError,
    LLMRateLimitError,
    LLMResponseFormatError,
    LLMTimeoutError,
)
from rag_benchmark.llm.groq_client import GroqClient


def _make_mock_response(
    content: str = "Test answer.",
    model: str = "openai/gpt-oss-120b",
    prompt_tokens: int = 12,
    completion_tokens: int = 4,
) -> SimpleNamespace:
    return SimpleNamespace(
        id="resp_123",
        model=model,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


@pytest.mark.unit
def test_groq_client_missing_key_raises_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMAuthenticationError, match="GROQ_API_KEY"):
        GroqClient()


@pytest.mark.unit
def test_groq_client_repr_never_leaks_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "gsk_super_secret_token_value_12345"
    monkeypatch.setenv("GROQ_MODEL", "custom/model-id")
    client = GroqClient(api_key=secret)

    assert isinstance(client, LLMClient)
    assert client.model == "custom/model-id"
    assert secret not in repr(client)
    assert secret not in str(client)
    assert "***" in repr(client)


@pytest.mark.unit
def test_groq_client_generate_success_and_json_schema() -> None:
    client = GroqClient(api_key="gsk_test_key", max_retries=2)
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = [
        _make_mock_response(content="Hello world", prompt_tokens=10, completion_tokens=2),
        _make_mock_response(content='{"answer": "42"}', prompt_tokens=15, completion_tokens=5),
    ]
    client._client = mock_sdk

    res1 = client.generate([{"role": "user", "content": "Hi"}])
    assert res1.text == "Hello world"
    assert res1.model == "openai/gpt-oss-120b"
    assert res1.prompt_tokens == 10
    assert res1.completion_tokens == 2
    assert res1.total_tokens == 12
    assert res1.latency_ms is not None and res1.latency_ms >= 0.0
    assert res1.provider_metadata["finish_reason"] == "stop"

    res2 = client.generate([{"role": "user", "content": "JSON"}], response_schema=dict)
    assert res2.text == '{"answer": "42"}'
    _, call_kwargs = mock_sdk.chat.completions.create.call_args
    assert call_kwargs["response_format"] == {"type": "json_object"}


@pytest.mark.unit
def test_groq_client_rejects_invalid_json_for_schema() -> None:
    client = GroqClient(api_key="gsk_test_key")
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.return_value = _make_mock_response(content="not json")
    client._client = mock_sdk

    with pytest.raises(LLMResponseFormatError, match="non-JSON"):
        client.generate([{"role": "user", "content": "JSON"}], response_schema=dict)


@pytest.mark.unit
def test_groq_client_retries_timeout_and_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rag_benchmark.llm.groq_client.time.sleep", lambda _: None)

    client = GroqClient(api_key="gsk_test_key", max_retries=2)
    mock_sdk = MagicMock()
    client._client = mock_sdk

    mock_sdk.chat.completions.create.side_effect = TimeoutError("Request timeout")
    with pytest.raises(LLMTimeoutError, match="timed out"):
        client.generate([{"role": "user", "content": "Hi"}])
    assert mock_sdk.chat.completions.create.call_count == 2

    mock_sdk.chat.completions.create.reset_mock()
    mock_sdk.chat.completions.create.side_effect = RuntimeError("Error 429: rate limit exceeded")
    with pytest.raises(LLMRateLimitError, match="rate limit"):
        client.generate([{"role": "user", "content": "Hi"}])
    assert mock_sdk.chat.completions.create.call_count == 2


@pytest.mark.unit
def test_groq_client_auth_error_does_not_retry_and_hides_key() -> None:
    client = GroqClient(api_key="gsk_secret_abc", max_retries=3)
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = RuntimeError("401 Invalid API key")
    client._client = mock_sdk

    with pytest.raises(LLMAuthenticationError) as exc_info:
        client.generate([{"role": "user", "content": "Hi"}])
    assert mock_sdk.chat.completions.create.call_count == 1
    assert "gsk_secret_abc" not in str(exc_info.value)


@pytest.mark.unit
def test_groq_client_empty_messages_raises_error() -> None:
    client = GroqClient(api_key="gsk_test_key")
    with pytest.raises(LLMError, match="non-empty"):
        client.generate([])

