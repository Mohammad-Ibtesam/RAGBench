"""Groq API client adapter (Milestone 6 Contract).

Authoritative contract: AGENTS.md Section 6 (M6) and Section 3.3.
Implements the LLMClient protocol using the official Groq Python SDK.
Protects credentials by never logging or displaying the API key.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from rag_benchmark.llm.base import (
    LLMAuthenticationError,
    LLMError,
    LLMRateLimitError,
    LLMResponseFormatError,
    LLMTimeoutError,
)
from rag_benchmark.schemas import LLMResponse


class GroqClient:
    """Production Groq LLM client implementing the LLMClient protocol."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "openai/gpt-oss-120b",
        temperature: float = 0.0,
        max_retries: int = 3,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model = os.environ.get("GROQ_MODEL", model)
        self.temperature = temperature
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds

        # Read API key from parameter or environment
        resolved_key = api_key or os.environ.get("GROQ_API_KEY")
        if not resolved_key:
            raise LLMAuthenticationError(
                "GROQ_API_KEY is not set. Provide api_key argument or set GROQ_API_KEY environment variable."
            )
        self._api_key = resolved_key
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazily initialize the Groq SDK client."""
        if self._client is None:
            try:
                from groq import Groq
            except ImportError as exc:
                raise LLMError(
                    "The 'groq' package is required. Install it with: pip install groq"
                ) from exc
            self._client = Groq(api_key=self._api_key, timeout=self.timeout_seconds)
        return self._client

    def __repr__(self) -> str:
        # Never leak API key in logs or string representations
        return (
            f"GroqClient(model={self.model!r}, temperature={self.temperature}, "
            f"max_retries={self.max_retries}, timeout_seconds={self.timeout_seconds}, "
            f"api_key='***')"
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        response_schema: type | dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Call Groq API with bounded retries and token/latency capture."""
        if not messages:
            raise LLMError("messages must be a non-empty list of chat messages.")

        effective_temp = temperature if temperature is not None else self.temperature
        client = self._get_client()

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": effective_temp,
        }
        if response_schema is not None:
            kwargs["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            start_ms = time.monotonic() * 1000
            try:
                response = client.chat.completions.create(**kwargs)
                latency_ms = time.monotonic() * 1000 - start_ms

                choice = response.choices[0] if response.choices else None
                text = choice.message.content if choice and choice.message else ""
                usage = response.usage

                prompt_tokens = usage.prompt_tokens if usage else None
                completion_tokens = usage.completion_tokens if usage else None

                if response_schema is not None and text:
                    try:
                        json.loads(text)
                    except json.JSONDecodeError as exc:
                        raise LLMResponseFormatError(
                            f"Groq returned non-JSON response when JSON was requested: {exc}"
                        ) from exc

                return LLMResponse(
                    text=text or "",
                    model=response.model or self.model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=round(latency_ms, 2),
                    provider_metadata={
                        "finish_reason": choice.finish_reason if choice else None,
                        "response_id": response.id if hasattr(response, "id") else None,
                    },
                )

            except LLMResponseFormatError:
                raise
            except Exception as exc:
                last_error = exc
                exc_type = type(exc).__name__
                exc_msg = str(exc).lower()

                # Map known error types
                if "authentication" in exc_msg or "401" in exc_msg or "invalid api key" in exc_msg:
                    raise LLMAuthenticationError(
                        f"Groq authentication failed: {exc}"
                    ) from exc

                if "timeout" in exc_type.lower() or "timeout" in exc_msg:
                    if attempt >= self.max_retries:
                        raise LLMTimeoutError(
                            f"Groq request timed out after {self.max_retries} attempts: {exc}"
                        ) from exc

                if "rate" in exc_msg and "limit" in exc_msg or "429" in exc_msg:
                    if attempt >= self.max_retries:
                        raise LLMRateLimitError(
                            f"Groq rate limit exceeded after {self.max_retries} attempts: {exc}"
                        ) from exc
                    # Exponential backoff for rate limits
                    time.sleep(min(2 ** attempt, 30))
                    continue

                if attempt >= self.max_retries:
                    raise LLMError(
                        f"Groq API call failed after {self.max_retries} attempts: {exc}"
                    ) from exc

                # Brief pause before retry for transient errors
                time.sleep(min(2 ** (attempt - 1), 10))

        raise LLMError(
            f"Groq API call failed after {self.max_retries} attempts: {last_error}"
        )
