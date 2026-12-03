"""Generate paired Standard RAG and Agentic RAG datasets for RAGAS evaluation.

Runs both StandardRAGPipeline and AgenticRAGPipeline on a deterministic sample
of HotpotQA examples (default: 20) and writes two JSON files matching the
ragas_eval.py sample schema:
  - <output_dir>/standard_ragas.json
  - <output_dir>/agentic_ragas.json

Usage:
    python generate_ragas_datasets.py --limit 20 --seed 42 --output-dir ragas_data
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback
    load_dotenv = None

from rag_benchmark.agentic_rag.orchestrator import AgenticRAGPipeline
from rag_benchmark.config import load_config
from rag_benchmark.ingestion.hotpotqa import (
    load_hotpotqa,
    select_sample,
    to_question_input,
)
from rag_benchmark.llm.groq_client import GroqClient
from rag_benchmark.retrieval.cache import EmbeddingCache, load_cache, save_cache
from rag_benchmark.retrieval.embeddings import SentenceTransformerEmbeddingModel
from rag_benchmark.retrieval.retriever import DenseRetriever
from rag_benchmark.schemas import BenchmarkExample, RAGRunResult
from rag_benchmark.standard_rag.pipeline import StandardRAGPipeline


def extract_retrieved_contexts(result: RAGRunResult) -> list[str]:
    """Extract deduplicated retrieved passage texts from a pipeline trace."""
    contexts: list[str] = []
    seen_ids: set[str] = set()

    if result.system_name == "standard":
        raw_results = result.trace.get("retrieval", {}).get("results", [])
        for item in raw_results:
            passage = item.get("passage", {})
            pid = passage.get("passage_id")
            text = passage.get("text", "")
            if pid and pid not in seen_ids and text:
                seen_ids.add(pid)
                contexts.append(text)
    else:
        sub_q_results = (
            result.trace.get("evidence", {}).get("sub_question_results", {})
        )
        for res_list in sub_q_results.values():
            for item in res_list:
                passage = item.get("passage", {})
                pid = passage.get("passage_id")
                text = passage.get("text", "")
                if pid and pid not in seen_ids and text:
                    seen_ids.add(pid)
                    contexts.append(text)

    return contexts


def to_ragas_sample(example: BenchmarkExample, result: RAGRunResult) -> dict[str, Any]:
    """Convert a BenchmarkExample + RAGRunResult into a ragas_eval.py sample dict."""
    if result.error:
        raise RuntimeError(
            f"{result.system_name} failed on {example.example_id}: {result.error}"
        )

    contexts = extract_retrieved_contexts(result)
    if not contexts:
        contexts = [p.text for p in example.passages[:1]]

    reference = example.gold_answers[0] if example.gold_answers else ""
    return {
        "user_input": example.question,
        "retrieved_contexts": contexts,
        "response": result.answer,
        "reference": reference,
    }


def generate_datasets(
    *,
    config_path: str = "configs/default.yaml",
    limit: int = 10,
    seed: int = 42,
    output_dir: Path = Path("ragas_data"),
) -> tuple[Path, Path]:
    """Run Standard and Agentic RAG on HotpotQA sample and save RAGAS JSONs."""
    if load_dotenv is not None:
        load_dotenv()

    config = load_config(config_path)
    examples = load_hotpotqa(config.dataset.file_path, split=config.dataset.split)
    selected = select_sample(examples, limit=limit, seed=seed)

    embedding_model = SentenceTransformerEmbeddingModel(
        model_id=config.retrieval.embedding_model_id,
        device=config.retrieval.device,
        batch_size=config.retrieval.batch_size,
    )
    cache_dir = Path(config.retrieval.cache_dir)
    cache_file = cache_dir / "embedding_cache.json"
    if cache_file.exists():
        cache = load_cache(cache_file)
    else:
        cache = EmbeddingCache(model_id=embedding_model.model_id)

    retriever = DenseRetriever(embedding_model=embedding_model, cache=cache)
    llm = GroqClient(
        api_key=config.llm.api_key or os.environ.get("GROQ_API_KEY"),
        model=config.llm.model,
        temperature=config.llm.temperature,
        max_retries=config.llm.max_retries,
        timeout_seconds=config.llm.timeout_seconds,
    )

    standard_pipeline = StandardRAGPipeline(
        retriever=retriever,
        llm=llm,
        k=config.standard_rag.top_k,
        temperature=config.llm.temperature,
    )
    agentic_pipeline = AgenticRAGPipeline(
        retriever=retriever,
        llm=llm,
        max_rounds=config.agentic_rag.max_rounds,
        max_sub_questions=config.agentic_rag.max_sub_questions,
        k=config.agentic_rag.top_k,
        max_llm_calls=config.agentic_rag.max_llm_calls,
    )

    standard_samples: list[dict[str, Any]] = []
    agentic_samples: list[dict[str, Any]] = []

    for idx, example in enumerate(selected, start=1):
        print(f"[{idx}/{len(selected)}] Running {example.example_id}...")
        q_input = to_question_input(example)
        std_res = standard_pipeline.run(q_input)
        ag_res = agentic_pipeline.run(q_input)

        standard_samples.append(to_ragas_sample(example, std_res))
        agentic_samples.append(to_ragas_sample(example, ag_res))

    save_cache(cache_dir, cache)

    output_dir.mkdir(parents=True, exist_ok=True)
    standard_path = output_dir / "standard_ragas.json"
    agentic_path = output_dir / "agentic_ragas.json"

    standard_path.write_text(
        json.dumps(standard_samples, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    agentic_path.write_text(
        json.dumps(agentic_samples, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return standard_path, agentic_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Standard & Agentic RAG and export RAGAS JSON datasets."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("ragas_data"))
    args = parser.parse_args()

    std_path, ag_path = generate_datasets(
        config_path=args.config,
        limit=args.limit,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(f"Saved Standard RAG dataset ({args.limit} samples): {std_path}")
    print(f"Saved Agentic RAG dataset ({args.limit} samples): {ag_path}")


if __name__ == "__main__":
    main()

