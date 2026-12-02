"""Paired experiment execution and reproducible result persistence."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import uuid
from typing import Any, Protocol

from rag_benchmark.config import AppConfig, validate_config
from rag_benchmark.evaluation.answer_metrics import exact_match_score, f1_score
from rag_benchmark.evaluation.comparison import (
    compare_paired_runs,
    extract_retrieved_passage_ids,
)
from rag_benchmark.evaluation.efficiency_metrics import calculate_efficiency_metrics
from rag_benchmark.evaluation.retrieval_metrics import supporting_fact_metrics
from rag_benchmark.experiments.result_store import write_csv, write_jsonl
from rag_benchmark.ingestion.hotpotqa import load_hotpotqa, select_sample
from rag_benchmark.schemas import (
    BenchmarkExample,
    ExperimentSummary,
    RAGRunResult,
)

_SYSTEMS = ("standard", "agentic")


class _Pipeline(Protocol):
    def run(self, question_input: Any) -> RAGRunResult: ...


def _redact(value: Any, secret: str | None) -> Any:
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]") if secret else value
    if isinstance(value, list):
        return [_redact(item, secret) for item in value]
    if isinstance(value, tuple):
        return [_redact(item, secret) for item in value]
    if isinstance(value, dict):
        return {
            str(_redact(key, secret)): _redact(item, secret)
            for key, item in value.items()
        }
    return value


def _passage_pool_fingerprint(examples: list[BenchmarkExample]) -> str:
    pool = [
        {
            "example_id": example.example_id,
            "passages": [
                {
                    "passage_id": passage.passage_id,
                    "title": passage.title,
                    "text": passage.text,
                    "sentence_indices": passage.sentence_indices,
                }
                for passage in sorted(
                    example.passages, key=lambda item: item.passage_id
                )
            ],
        }
        for example in sorted(examples, key=lambda item: item.example_id)
    ]
    payload = json.dumps(pool, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_fingerprint(module: Any) -> str:
    source_path = Path(inspect.getsourcefile(module) or "")
    if not source_path.is_file():
        raise FileNotFoundError(f"Unable to fingerprint prompt source: {source_path}")
    return hashlib.sha256(source_path.read_bytes()).hexdigest()


def _safe_config(config: AppConfig) -> dict[str, Any]:
    snapshot = asdict(config)
    snapshot.get("llm", {}).pop("api_key", None)
    return snapshot


def _effective_model_id(config: AppConfig) -> str:
    return os.environ.get("GROQ_MODEL", config.llm.model)


def _safe_path_component(value: str) -> str:
    component = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return component or "experiment"


def _build_pipelines(
    config: AppConfig,
    systems: list[str],
    overrides: dict[str, _Pipeline],
) -> tuple[dict[str, _Pipeline], Any | None]:
    pipelines = {name: overrides[name] for name in systems if name in overrides}
    missing = [name for name in systems if name not in pipelines]
    if not missing:
        return pipelines, None

    if config.llm.provider != "groq":
        raise ValueError(
            f"Unsupported generation provider {config.llm.provider!r}; "
            "production pipelines currently require 'groq'."
        )

    from rag_benchmark.agentic_rag.orchestrator import AgenticRAGPipeline
    from rag_benchmark.llm.groq_client import GroqClient
    from rag_benchmark.retrieval.cache import EmbeddingCache, load_cache
    from rag_benchmark.retrieval.embeddings import SentenceTransformerEmbeddingModel
    from rag_benchmark.retrieval.retriever import DenseRetriever
    from rag_benchmark.standard_rag.pipeline import StandardRAGPipeline

    embedding_model = SentenceTransformerEmbeddingModel(
        model_id=config.retrieval.embedding_model_id,
        device=config.retrieval.device,
        batch_size=config.retrieval.batch_size,
    )
    cache_path = Path(config.retrieval.cache_dir) / "embedding_cache.json"
    if cache_path.exists():
        cache = load_cache(cache_path)
        if cache.model_id != embedding_model.model_id:
            cache = EmbeddingCache(model_id=embedding_model.model_id)
    else:
        cache = EmbeddingCache(model_id=embedding_model.model_id)
    retriever = DenseRetriever(embedding_model=embedding_model, cache=cache)
    llm = GroqClient(
        api_key=config.llm.api_key,
        model=_effective_model_id(config),
        temperature=config.llm.temperature,
        max_retries=config.llm.max_retries,
        timeout_seconds=config.llm.timeout_seconds,
    )

    for name in missing:
        if name == "standard":
            pipelines[name] = StandardRAGPipeline(
                retriever=retriever,
                llm=llm,
                k=config.standard_rag.top_k,
                temperature=config.llm.temperature,
            )
        else:
            pipelines[name] = AgenticRAGPipeline(
                retriever=retriever,
                llm=llm,
                max_rounds=config.agentic_rag.max_rounds,
                max_sub_questions=config.agentic_rag.max_sub_questions,
                k=config.agentic_rag.top_k,
                max_llm_calls=config.agentic_rag.max_llm_calls,
            )
    return pipelines, (cache_path, cache)


def _run_record(
    *,
    result: RAGRunResult,
    example: BenchmarkExample,
    experiment_id: str,
    timestamp: str,
    provider: str,
    model_id: str,
    embedding_model_id: str,
    passage_pool_fingerprint: str,
    generation_parameters: dict[str, Any],
    secret: str | None,
) -> dict[str, Any]:
    record = {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "system_name": result.system_name,
        "dataset_name": example.dataset_name,
        "split": example.metadata.get("split"),
        "example_id": result.example_id,
        "question": example.question,
        "provider": provider,
        "model_id": model_id,
        "generation_parameters": generation_parameters,
        "embedding_model_id": embedding_model_id,
        "passage_pool_fingerprint": passage_pool_fingerprint,
        "answer": result.answer,
        "source_passage_ids": result.source_passage_ids,
        "trace": result.trace,
        "metrics": result.metrics,
        "error": result.error,
    }
    return _redact(record, secret)


def _system_summary(
    system_name: str,
    results: list[RAGRunResult],
    examples_by_id: dict[str, BenchmarkExample],
) -> tuple[dict[str, Any], dict[str, Any]]:
    scores: list[dict[str, float]] = []
    for result in results:
        example = examples_by_id[result.example_id]
        if not example.gold_answers:
            raise ValueError(
                f"Benchmark example {example.example_id!r} has no gold answer."
            )
        scores.append(
            {
                "exact_match": max(
                    exact_match_score(result.answer, gold)
                    for gold in example.gold_answers
                ),
                "f1": max(f1_score(result.answer, gold)[0] for gold in example.gold_answers),
                **supporting_fact_metrics(
                    extract_retrieved_passage_ids(result),
                    example.supporting_facts,
                    {passage.passage_id: passage for passage in example.passages},
                ),
            }
        )

    count = len(scores)
    quality = {
        key: sum(score[key] for score in scores) / count if count else 0.0
        for key in (
            "exact_match",
            "f1",
            "supporting_fact_precision",
            "supporting_fact_recall",
            "supporting_fact_f1",
        )
    }
    efficiency = calculate_efficiency_metrics(results)
    return (
        {"system": system_name, **quality, **efficiency},
        {**quality, **efficiency},
    )


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def run_experiment(
    config: AppConfig,
    systems: list[str] | None = None,
    examples: list[BenchmarkExample] | None = None,
    *,
    pipeline_overrides: dict[str, _Pipeline] | None = None,
) -> ExperimentSummary:
    """Run configured systems on one deterministic sample and persist artifacts.

    When ``examples`` is omitted, the configured dataset file is loaded. Runs
    are written to a new, uniquely named directory; existing experiment output
    is never silently overwritten or resumed.
    """
    validate_config(config)
    selected_systems = list(_SYSTEMS if systems is None else systems)
    if not selected_systems:
        raise ValueError("At least one system must be selected.")
    if len(selected_systems) != len(set(selected_systems)):
        raise ValueError("Duplicate system names are not allowed.")
    invalid_systems = sorted(set(selected_systems) - set(_SYSTEMS))
    if invalid_systems:
        raise ValueError(f"Unsupported system names: {invalid_systems}.")

    source_examples = examples
    if source_examples is None:
        if config.dataset.name != "hotpotqa":
            raise ValueError(
                f"Unsupported dataset {config.dataset.name!r}; M15 currently supports HotpotQA."
            )
        source_examples = load_hotpotqa(
            config.dataset.file_path,
            split=config.dataset.split,
        )
    ids = [example.example_id for example in source_examples]
    if len(ids) != len(set(ids)):
        raise ValueError("Cannot run experiment with duplicate example IDs.")

    sample_limit = config.dataset.sample_limit
    if len(source_examples) < sample_limit:
        raise ValueError(
            f"Configured sample limit is {sample_limit}, but only "
            f"{len(source_examples)} examples are available."
        )
    selected_examples = select_sample(
        source_examples,
        limit=sample_limit,
        seed=config.dataset.sample_seed,
    )
    if len(selected_examples) != sample_limit:
        raise ValueError(
            f"Sample selection returned {len(selected_examples)} examples; "
            f"expected {sample_limit}."
        )
    examples_without_gold = [
        example.example_id for example in selected_examples if not example.gold_answers
    ]
    if examples_without_gold:
        raise ValueError(
            "Every selected example must have at least one gold answer; missing for "
            f"{examples_without_gold[:5]}."
        )

    overrides = pipeline_overrides or {}
    unknown_overrides = sorted(set(overrides) - set(_SYSTEMS))
    if unknown_overrides:
        raise ValueError(f"Unsupported pipeline override names: {unknown_overrides}.")
    pipelines, cache_info = _build_pipelines(config, selected_systems, overrides)

    timestamp_dt = datetime.now(timezone.utc)
    timestamp = timestamp_dt.isoformat(timespec="microseconds").replace("+00:00", "Z")
    experiment_id = (
        f"{_safe_path_component(config.experiment.name)}_"
        f"{timestamp_dt.strftime('%Y%m%dT%H%M%S%fZ')}_"
        f"{uuid.uuid4().hex[:8]}"
    )
    results_root = Path(config.experiment.results_dir)
    run_directory = results_root / experiment_id
    run_directory.mkdir(parents=True, exist_ok=False)

    model_id = _effective_model_id(config)
    embedding_model_id = config.retrieval.embedding_model_id
    pool_fingerprint = _passage_pool_fingerprint(selected_examples)
    prompt_versions: dict[str, str] = {}
    from rag_benchmark.agentic_rag import prompts as agentic_prompts
    from rag_benchmark.standard_rag import prompts as standard_prompts

    prompt_versions["standard"] = _source_fingerprint(standard_prompts)
    prompt_versions["agentic"] = _source_fingerprint(agentic_prompts)

    secret = config.llm.api_key or os.environ.get("GROQ_API_KEY")
    config_snapshot = _redact(_safe_config(config), secret)
    manifest_path = run_directory / "manifest.json"
    manifest: dict[str, Any] = {
        "experiment_id": experiment_id,
        "timestamp": timestamp,
        "status": "running",
        "dataset": {"name": config.dataset.name, "split": config.dataset.split},
        "sample": {
            "limit": sample_limit,
            "seed": config.dataset.sample_seed,
            "example_ids": [example.example_id for example in selected_examples],
        },
        "systems": selected_systems,
        "provider": config.llm.provider,
        "model_id": model_id,
        "generation_parameters": {"temperature": config.llm.temperature},
        "embedding_model_id": embedding_model_id,
        "passage_pool_fingerprint": pool_fingerprint,
        "prompt_versions": prompt_versions,
        "config": config_snapshot,
    }
    _write_manifest(manifest_path, manifest)

    examples_by_id = {example.example_id: example for example in selected_examples}
    run_results: dict[str, list[RAGRunResult]] = {
        system_name: [] for system_name in selected_systems
    }
    records: list[dict[str, Any]] = []

    for example in selected_examples:
        question_input = example.to_question_input()
        for system_name in selected_systems:
            try:
                result = pipelines[system_name].run(question_input)
            except Exception as exc:
                result = RAGRunResult(
                    example_id=example.example_id,
                    system_name=system_name,  # type: ignore[arg-type]
                    answer="",
                    error=str(exc),
                )
            if not isinstance(result, RAGRunResult):
                raise TypeError(
                    f"Pipeline {system_name!r} must return RAGRunResult, "
                    f"got {type(result).__name__}."
                )
            if result.example_id != example.example_id:
                raise ValueError(
                    f"Pipeline {system_name!r} returned example_id "
                    f"{result.example_id!r} for input {example.example_id!r}."
                )
            if result.system_name != system_name:
                raise ValueError(
                    f"Pipeline {system_name!r} returned system_name "
                    f"{result.system_name!r}."
                )
            run_results[system_name].append(result)
            records.append(
                _run_record(
                    result=result,
                    example=example,
                    experiment_id=experiment_id,
                    timestamp=timestamp,
                    provider=config.llm.provider,
                    model_id=model_id,
                    embedding_model_id=embedding_model_id,
                    passage_pool_fingerprint=pool_fingerprint,
                    generation_parameters={"temperature": config.llm.temperature},
                    secret=secret,
                )
            )

    raw_results_path = run_directory / "per_example_results.jsonl"
    write_jsonl(raw_results_path, records)

    summaries: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    for system_name, system_results in run_results.items():
        row, metrics_summary = _system_summary(
            system_name, system_results, examples_by_id
        )
        summaries[system_name] = metrics_summary
        summary_rows.append(row)
    summary_path = run_directory / "summary.csv"
    write_csv(summary_path, summary_rows)

    paired_summary: dict[str, Any] = {}
    paired_path: Path | None = None
    if set(selected_systems) == set(_SYSTEMS):
        comparison = compare_paired_runs(
            run_results["standard"],
            run_results["agentic"],
            selected_examples,
        )
        paired_summary = comparison["summary"]
        paired_path = run_directory / "paired_comparison.csv"
        write_csv(
            paired_path,
            [record.to_dict() for record in comparison["paired_records"]],
        )

    if cache_info is not None:
        from rag_benchmark.retrieval.cache import save_cache

        cache_path, cache = cache_info
        save_cache(cache_path, cache)

    error_count = sum(result.error is not None for results in run_results.values() for result in results)
    manifest.update(
        {
            "status": "complete",
            "error_count": error_count,
            "artifacts": {
                "per_example_results": str(raw_results_path),
                "summary": str(summary_path),
                **({"paired_comparison": str(paired_path)} if paired_path else {}),
            },
        }
    )
    _write_manifest(manifest_path, _redact(manifest, secret))

    return ExperimentSummary(
        experiment_id=experiment_id,
        timestamp=timestamp,
        dataset_name=config.dataset.name,
        split=config.dataset.split,
        sample_size=len(selected_examples),
        sample_seed=config.dataset.sample_seed,
        model_id=model_id,
        embedding_model_id=embedding_model_id,
        sample_example_ids=[example.example_id for example in selected_examples],
        standard_metrics_summary=summaries.get("standard", {}),
        agentic_metrics_summary=summaries.get("agentic", {}),
        paired_comparison_summary=paired_summary,
        artifacts={
            "run_directory": str(run_directory),
            "manifest": str(manifest_path),
            "per_example_results": str(raw_results_path),
            "summary": str(summary_path),
            **({"paired_comparison": str(paired_path)} if paired_path else {}),
        },
    )
