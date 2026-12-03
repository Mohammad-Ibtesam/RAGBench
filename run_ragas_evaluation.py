"""Standalone RAGAS evaluation of one JSON dataset using local Ollama."""

import argparse
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics import AnswerRelevancy, FactualCorrectness, Faithfulness


def load_dataset(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8") as dataset_file:
            dataset = json.load(dataset_file)
    except FileNotFoundError as error:
        raise SystemExit(f"Dataset file does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"Dataset is not valid JSON ({path}:{error.lineno}:{error.colno}): "
            f"{error.msg}"
        ) from error

    if not isinstance(dataset, list) or not dataset:
        raise SystemExit("Dataset must be a non-empty JSON array.")
    required_fields = {"user_input", "retrieved_contexts", "response", "reference"}
    for index, sample in enumerate(dataset):
        if not isinstance(sample, dict) or not required_fields.issubset(sample):
            raise SystemExit(
                f"Dataset example {index} must be an object containing: "
                f"{', '.join(sorted(required_fields))}."
            )
        for field in ("user_input", "response", "reference"):
            if not isinstance(sample[field], str) or not sample[field].strip():
                raise SystemExit(
                    f"Dataset example {index}: {field!r} must be a non-empty string."
                )
        contexts = sample["retrieved_contexts"]
        if not isinstance(contexts, list) or any(
            not isinstance(context, str) or not context.strip() for context in contexts
        ):
            raise SystemExit(
                f"Dataset example {index}: 'retrieved_contexts' must be a list of "
                "non-empty strings."
            )
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a RAGAS JSON dataset using Ollama and local embeddings."
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help="JSON array with user_input, retrieved_contexts, response, and reference.",
    )
    args = parser.parse_args()

    load_dotenv()

    dataset = EvaluationDataset.from_list(load_dataset(args.dataset))

    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    if not ollama_url.endswith("/v1"):
        ollama_url += "/v1"
    evaluator_llm = llm_factory(
        os.getenv("OLLAMA_MODEL", "gemma4:12b"),
        provider="openai",
        client=AsyncOpenAI(
            api_key="ollama",
            base_url=ollama_url,
        ),
    )
    evaluator_embeddings = HuggingFaceEmbeddings(
        model=os.getenv(
            "RAGAS_EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        ),
        device="cpu",
    )

    results = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), FactualCorrectness(), AnswerRelevancy()],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )
    print(results)


if __name__ == "__main__":
    main()