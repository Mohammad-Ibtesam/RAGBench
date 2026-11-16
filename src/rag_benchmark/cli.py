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
import sys
from pathlib import Path

from rag_benchmark.config import load_config, validate_config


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


def main(argv: list[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.command == "validate":
        return handle_validate(args.config)

    elif args.command == "prepare-passages":
        print(f"Preparing passages for {args.dataset}:{args.split} (limit={args.limit}, seed={args.seed})...")
        print("Note: Passage preparation will be executed in Milestone 4.")
        return 0

    elif args.command == "run":
        print(f"Running system '{args.system}' on {args.dataset}:{args.split} (limit={args.limit})...")
        print("Note: Execution will be available upon Milestone 7/13 completion.")
        return 0

    elif args.command == "run-paired":
        print(f"Running paired benchmark on {args.dataset}:{args.split} (limit={args.limit}, seed={args.seed})...")
        print("Note: Paired experiment runner will be executed in Milestone 15.")
        return 0

    elif args.command == "evaluate":
        print(f"Evaluating results in {args.results_dir} for {args.dataset}:{args.split}...")
        print("Note: Evaluation and report generation will be executed in Milestone 16.")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
