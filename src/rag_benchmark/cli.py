"""Command-line interface for RAGBench benchmark suite.

Authoritative contract: AGENTS.md Section 14.
Provides CLI subcommands:
- validate: Check configuration and dataset availability.
- prepare-passages: Precompute and cache passage embeddings.
- run: Run a single pipeline on a sample.
- run-paired: Run Standard RAG and Agentic RAG on identical sample.
- evaluate: Score outputs, generate statistical comparisons and reports.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

from rag_benchmark.config import load_config, scrub_secrets, validate_config


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-benchmark",
        description="Benchmark comparing Standard RAG vs Agentic RAG on HotpotQA",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file (default: configs/default.yaml)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. validate
    subparsers.add_parser("validate", help="Validate configuration and dataset path")

    # 2. prepare-passages
    prep_parser = subparsers.add_parser(
        "prepare-passages", help="Prepare and cache passage embeddings"
    )
    prep_parser.add_argument("--dataset", type=str, default="hotpotqa")
    prep_parser.add_argument("--split", type=str, default="dev")
    prep_parser.add_argument("--limit", type=int, default=250)
    prep_parser.add_argument("--seed", type=int, default=42)

    # 3. run
    run_parser = subparsers.add_parser("run", help="Run a single system on a sample")
    run_parser.add_argument(
        "--system", choices=["standard", "agentic"], required=True
    )
    run_parser.add_argument("--dataset", type=str, default="hotpotqa")
    run_parser.add_argument("--split", type=str, default="dev")
    run_parser.add_argument("--limit", type=int, default=5)
    run_parser.add_argument("--seed", type=int, default=42)

    # 4. run-paired
    paired_parser = subparsers.add_parser(
        "run-paired", help="Run Standard and Agentic RAG on identical sample"
    )
    paired_parser.add_argument("--dataset", type=str, default="hotpotqa")
    paired_parser.add_argument("--split", type=str, default="dev")
    paired_parser.add_argument("--limit", type=int, default=250)
    paired_parser.add_argument("--seed", type=int, default=42)

    # 5. evaluate
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate runs and generate report")
    eval_parser.add_argument("--dataset", type=str, default="hotpotqa")
    eval_parser.add_argument("--split", type=str, default="dev")
    eval_parser.add_argument("--results-dir", type=str, default="results")
    eval_parser.add_argument(
        "--experiment-id",
        type=str,
        default=None,
        help="Experiment ID when results-dir contains multiple matching runs",
    )

    return parser


def handle_validate(config_path: str) -> int:
    """Validate configuration file and report status."""
    try:
        cfg = load_config(config_path)
        validate_config(cfg)
        print(f"Configuration is valid: {config_path}")
        print(f"  Experiment: {cfg.experiment.name} (seed={cfg.experiment.seed})")
        print(f"  Dataset: {cfg.dataset.name}:{cfg.dataset.split}")
        print(f"  Dataset file path: {cfg.dataset.file_path}")
        ds_file = Path(cfg.dataset.file_path)
        if ds_file.exists():
            print(f"  Dataset file exists: {ds_file.resolve()}")
        else:
            print(f"  Dataset file not found at {ds_file}. (Use test fixture for offline testing)")
        print(f"  Embedding model: {cfg.retrieval.embedding_model_id}")
        print(f"  Groq model: {cfg.llm.model}")
        return 0
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1


def _handle_run_experiment(
    *,
    config_path: str,
    systems: list[str],
    dataset: str,
    split: str,
    limit: int,
    seed: int,
) -> int:
    """Apply command-line overrides and execute an experiment."""
    config = None
    try:
        config = load_config(config_path)
        config.dataset.name = dataset
        config.dataset.split = split
        config.dataset.sample_limit = limit
        config.dataset.sample_seed = seed
        config.experiment.sample_size = limit
        config.experiment.seed = seed
        from rag_benchmark.experiments.runner import run_experiment

        summary = run_experiment(config, systems=systems)
    except Exception as exc:
        secret = config.llm.api_key if config is not None else os.environ.get("GROQ_API_KEY")
        message = scrub_secrets(str(exc), secret)
        print(f"Experiment failed: {message}", file=sys.stderr)
        return 1

    print(f"Experiment completed: {summary.experiment_id}")
    print(f"  Examples: {summary.sample_size}")
    print(f"  Model: {summary.model_id}")
    print(f"  Artifacts: {summary.artifacts['run_directory']}")
    if summary.paired_comparison_summary:
        paired = summary.paired_comparison_summary
        print(
            "  Paired outcomes: "
            f"{paired['wins']} wins, {paired['ties']} ties, "
            f"{paired['regressions']} regressions"
        )
    return 0


def _handle_prepare_passages(
    *,
    config_path: str,
    dataset: str,
    split: str,
    limit: int,
    seed: int,
) -> int:
    """Precompute selected HotpotQA passage embeddings into the shared cache."""
    config = None
    try:
        config = load_config(config_path)
        config.dataset.name = dataset
        config.dataset.split = split
        config.dataset.sample_limit = limit
        config.dataset.sample_seed = seed
        validate_config(config)

        if dataset != "hotpotqa":
            raise ValueError(
                f"Unsupported dataset {dataset!r}; passage preparation currently "
                "supports HotpotQA."
            )

        from rag_benchmark.ingestion.hotpotqa import load_hotpotqa, select_sample
        from rag_benchmark.retrieval.cache import (
            EmbeddingCache,
            load_cache,
            save_cache,
        )
        from rag_benchmark.retrieval.embeddings import (
            SentenceTransformerEmbeddingModel,
        )

        source_examples = load_hotpotqa(config.dataset.file_path, split=split)
        if len(source_examples) < limit:
            raise ValueError(
                f"Requested {limit} examples, but only {len(source_examples)} "
                f"are available in {dataset}:{split}."
            )
        selected_examples = select_sample(source_examples, limit=limit, seed=seed)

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

        passages_by_id = {}
        for example in selected_examples:
            for passage in example.passages:
                previous = passages_by_id.get(passage.passage_id)
                if previous is not None and previous.text != passage.text:
                    raise ValueError(
                        f"Passage ID {passage.passage_id!r} maps to different text."
                    )
                passages_by_id[passage.passage_id] = passage

        missing: list[tuple[str, str, str]] = []
        for passage_id, passage in passages_by_id.items():
            text_hash = hashlib.sha256(passage.text.encode("utf-8")).hexdigest()
            if cache.get(passage_id, text_hash) is None:
                missing.append((passage_id, text_hash, passage.text))

        if missing:
            vectors = embedding_model.embed_documents(
                [text for _, _, text in missing]
            )
            if len(vectors) != len(missing):
                raise ValueError(
                    f"Embedding model returned {len(vectors)} vectors for "
                    f"{len(missing)} passages."
                )
            for (passage_id, text_hash, _), vector in zip(missing, vectors):
                cache.put(passage_id, text_hash, vector)

        save_cache(cache_path, cache)
    except Exception as exc:
        secret = config.llm.api_key if config is not None else os.environ.get("GROQ_API_KEY")
        message = scrub_secrets(str(exc), secret)
        print(f"Passage preparation failed: {message}", file=sys.stderr)
        return 1

    print(f"Passage preparation complete for {dataset}:{split}")
    print(f"  Examples: {len(selected_examples)} (seed={seed})")
    print(f"  Unique passages: {len(passages_by_id)}")
    print(f"  Newly embedded: {len(missing)}")
    print(f"  Cache: {cache_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.command == "validate":
        return handle_validate(args.config)

    elif args.command == "prepare-passages":
        return _handle_prepare_passages(
            config_path=args.config,
            dataset=args.dataset,
            split=args.split,
            limit=args.limit,
            seed=args.seed,
        )

    elif args.command == "run":
        return _handle_run_experiment(
            config_path=args.config,
            systems=[args.system],
            dataset=args.dataset,
            split=args.split,
            limit=args.limit,
            seed=args.seed,
        )

    elif args.command == "run-paired":
        return _handle_run_experiment(
            config_path=args.config,
            systems=["standard", "agentic"],
            dataset=args.dataset,
            split=args.split,
            limit=args.limit,
            seed=args.seed,
        )

    elif args.command == "evaluate":
        try:
            from rag_benchmark.evaluation.report import (
                evaluate_saved_experiment,
                find_experiment_directory,
            )

            experiment_dir = find_experiment_directory(
                args.results_dir,
                dataset_name=args.dataset,
                split=args.split,
                experiment_id=args.experiment_id,
            )
            result = evaluate_saved_experiment(experiment_dir)
        except Exception as exc:
            print(f"Evaluation failed: {exc}", file=sys.stderr)
            return 1
        print(f"Evaluation complete: {result['experiment_id']}")
        print(f"  Report: {result['report']}")
        for plot_path in result["plots"].values():
            print(f"  Plot: {plot_path}")
        print(f"  Failed example/system records: {result['error_count']}")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
