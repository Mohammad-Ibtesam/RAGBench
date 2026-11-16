"""Groq API client adapter (Milestone 6 Contract).

Authoritative contract: AGENTS.md Section 6 (M6) and Section 3.3.
Implements the LLMClient protocol using the official Groq Python SDK.
Protects credentials by never logging or displaying the API key.
"""

from __future__ import annotations

import os
from typing import Any

from rag_benchmark.llm.base import LLMAuthenticationError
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
        raise NotImplementedError(
            "M6 not implemented yet: GroqClient.generate will call Groq API."
        )
