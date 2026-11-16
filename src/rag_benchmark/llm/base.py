"""Provider-neutral LLM client interface and error hierarchy (Milestone 6 Contract).

Authoritative contract: AGENTS.md Section 6 (M6).
All generation and reasoning components interact strictly through the LLMClient protocol.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from rag_benchmark.schemas import LLMResponse


class LLMError(Exception):
    """Base exception for all LLM client failures."""

    pass


class LLMTimeoutError(LLMError):
    """Raised when an LLM request times out."""

    pass


class LLMRateLimitError(LLMError):
    """Raised when the LLM provider returns a 429 rate limit error."""

    pass


class LLMAuthenticationError(LLMError):
    """Raised when LLM API authentication fails (e.g. invalid or missing API key)."""

    pass


class LLMResponseFormatError(LLMError):
    """Raised when structured generation fails schema validation or produces malformed JSON."""

    pass


@runtime_checkable
class LLMClient(Protocol):
    """Provider-agnostic interface for generating text and structured outputs."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        response_schema: type | dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a generation request to the language model.

        Args:
            messages: List of chat messages (e.g. [{"role": "user", "content": "..."}]).
            temperature: Sampling temperature (0.0 for deterministic greedy decoding).
            response_schema: Optional dataclass or JSON schema dict for structured output.

        Returns:
            LLMResponse containing text, model ID, latency, and token usage.

        Raises:
            LLMTimeoutError: On request timeout.
            LLMRateLimitError: On rate limit exceeded after bounded retries.
            LLMAuthenticationError: On credential or authorization error.
            LLMResponseFormatError: On unparseable or non-conforming structured output.
            LLMError: On other fatal provider errors.
        """
        ...
