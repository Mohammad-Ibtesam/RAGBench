"""Standard RAG pipeline: single-pass retrieval and generation."""

from rag_benchmark.standard_rag.pipeline import StandardRAGPipeline
from rag_benchmark.standard_rag.prompts import build_standard_rag_prompt

__all__ = ["StandardRAGPipeline", "build_standard_rag_prompt"]
