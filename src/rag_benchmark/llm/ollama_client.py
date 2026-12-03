"""Ollama client adapter using its local chat API."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from rag_benchmark.llm.base import (
    LLMAuthenticationError,
    LLMError,
    LLMRateLimitError,
    LLMResponseFormatError,
    LLMTimeoutError,
)
from rag_benchmark.schemas import LLMResponse


class OllamaClient:
    """Local Ollama LLM client implementing the LLMClient protocol."""

    def __init__(
        self,
        model: str = "gemma4:12b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        max_retries: int = 3,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model = os.environ.get("OLLAMA_MODEL", model)
        self.base_url = os.environ.get("OLLAMA_BASE_URL", base_url).rstrip("/")
        self.temperature = temperature
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds

    def __repr__(self) -> str:
        return (
            f"OllamaClient(model={self.model!r}, base_url={self.base_url!r}, "
            f"temperature={self.temperature}, "
            f"max_retries={self.max_retries}, timeout_seconds={self.timeout_seconds}, "
            "local=True)"
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        response_schema: type | dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Call the local Ollama chat endpoint with bounded retries."""
        if not messages:
            raise LLMError("messages must be a non-empty list of chat messages.")

        effective_temp = temperature if temperature is not None else self.temperature
        request_data: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": effective_temp},
        }
        if response_schema is not None:
            request_data["format"] = (
                response_schema if isinstance(response_schema, dict) else "json"
            )

        last_error: Exception | None = None
        payload: dict[str, Any] | None = None
        latency_ms = 0.0
        for attempt in range(1, self.max_retries + 1):
            start = time.monotonic()
            try:
                response = httpx.post(
                    f"{self.base_url}/api/chat",
                    json=request_data,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                latency_ms = (time.monotonic() - start) * 1000
                break
            except httpx.TimeoutException as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise LLMTimeoutError(
                        f"Ollama request timed out after {self.max_retries} attempts."
                    ) from exc
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code
                if status_code in (401, 403):
                    raise LLMAuthenticationError(
                        f"Ollama rejected the request with HTTP {status_code}."
                    ) from exc
                if status_code == 404:
                    try:
                        detail = exc.response.json().get("error", exc.response.text)
                    except (ValueError, AttributeError):
                        detail = exc.response.text
                    if "not found" in str(detail).lower():
                        raise LLMError(
                            f"Ollama model {self.model!r} is not available. "
                            f"Run 'ollama pull {self.model}' and try again."
                        ) from exc
                    raise LLMError(
                        f"Ollama endpoint returned HTTP 404: {detail}"
                    ) from exc
                if status_code == 429:
                    last_error = exc
                    if attempt >= self.max_retries:
                        raise LLMRateLimitError(
                            f"Ollama rate limit exceeded after {self.max_retries} attempts."
                        ) from exc
                    time.sleep(min(2 ** attempt, 30))
                    continue
                if status_code < 500 or attempt >= self.max_retries:
                    raise LLMError(
                        f"Ollama request failed with HTTP {status_code}: "
                        f"{exc.response.text}"
                    ) from exc
                last_error = exc
            except httpx.RequestError as exc:
                raise LLMError(
                    f"Could not connect to Ollama at {self.base_url}. "
                    "Make sure Ollama is running."
                ) from exc
            except ValueError as exc:
                raise LLMError("Ollama returned an invalid JSON response.") from exc

            if attempt < self.max_retries:
                time.sleep(min(2 ** (attempt - 1), 10))

        if payload is None:
            raise LLMError(
                f"Ollama request failed after {self.max_retries} attempts: {last_error}"
            ) from last_error
        if not isinstance(payload, dict):
            raise LLMResponseFormatError("Ollama returned an unexpected response shape.")

        message = payload.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str):
            raise LLMResponseFormatError(
                "Ollama response did not contain message.content text."
            )
        if response_schema is not None:
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                raise LLMResponseFormatError(
                    f"Ollama returned non-JSON response when JSON was requested: {exc}"
                ) from exc

        response_model = payload.get("model")
        if not isinstance(response_model, str):
            response_model = self.model
        return LLMResponse(
            text=text,
            model=response_model,
            prompt_tokens=payload.get("prompt_eval_count"),
            completion_tokens=payload.get("eval_count"),
            latency_ms=round(latency_ms, 2),
            provider_metadata={
                "finish_reason": payload.get("done_reason"),
                "total_duration_ns": payload.get("total_duration"),
            },
        )
