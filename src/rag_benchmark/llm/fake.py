"""Fake LLM client for deterministic offline testing (Milestone 6 Contract).

Authoritative contract: AGENTS.md Section 6 (M6).
Supports sequential canned responses, message recording, simulated latency,
and JSON schema validation without making network requests or requiring API keys.
"""

from __future__ import annotations

import json
from typing import Any

from rag_benchmark.llm.base import LLMResponseFormatError
from rag_benchmark.schemas import LLMResponse


class FakeLLMClient:
    """Configurable fake LLM client for testing pipelines offline."""

    def __init__(
        self,
        canned_responses: list[str | dict[str, Any]] | None = None,
        model_name: str = "fake-model-oss-120b",
        default_response: str = "Default fake answer.",
    ) -> None:
        self.model_name = model_name
        self.default_response = default_response
        self._canned_responses = list(canned_responses) if canned_responses else []
        self._call_history: list[dict[str, Any]] = []

    @property
    def call_history(self) -> list[dict[str, Any]]:
        return self._call_history

    def add_canned_response(self, response: str | dict[str, Any]) -> None:
        self._canned_responses.append(response)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        response_schema: type | dict[str, Any] | None = None,
    ) -> LLMResponse:
        self._call_history.append(
            {
                "messages": messages,
                "temperature": temperature,
                "response_schema": response_schema,
            }
        )

        if self._canned_responses:
            raw_item = self._canned_responses.pop(0)
            if isinstance(raw_item, dict):
                text_response = json.dumps(raw_item)
            else:
                text_response = str(raw_item)
        else:
            text_response = self.default_response

        # If schema is expected, validate that the text parses as JSON
        if response_schema is not None:
            try:
                json.loads(text_response)
            except json.JSONDecodeError as err:
                raise LLMResponseFormatError(
                    f"Fake response is not valid JSON as expected by schema: {err}"
                ) from err

        # Generate realistic mock token usage based on text length
        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        prompt_tokens = max(1, prompt_chars // 4)
        completion_tokens = max(1, len(text_response) // 4)

        return LLMResponse(
            text=text_response,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=15.0,
            provider_metadata={"fake": True},
        )
