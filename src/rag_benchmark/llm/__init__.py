"""LLM client abstractions, fake client for offline testing, and Ollama adapter."""

from rag_benchmark.llm.base import LLMClient
from rag_benchmark.llm.fake import FakeLLMClient
from rag_benchmark.llm.ollama_client import OllamaClient

__all__ = ["LLMClient", "FakeLLMClient", "OllamaClient"]
