"""Split paired RAG outputs into separate RAGAS-compatible JSON datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


_SYSTEM_NAMES = ("standard", "agentic")


def _validate_string(value: Any, field: str, example_index: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Example {example_index}: {field!r} must be a non-empty string."
        )
    return value


def _validate_sample(
    sample: Any, system_name: str, example_index: int
) -> dict[str, Any]:
    if not isinstance(sample, dict):
        raise ValueError(
            f"Example {example_index}: {system_name!r} must be an object."
        )

    user_input = _validate_string(sample.get("user_input"), "user_input", example_index)
    reference = _validate_string(sample.get("reference"), "reference", example_index)
    response = _validate_string(sample.get("response"), "response", example_index)
    contexts = sample.get("retrieved_contexts")
    if not isinstance(contexts, list) or any(
        not isinstance(context, str) or not context.strip() for context in contexts
    ):
        raise ValueError(
            f"Example {example_index}: {system_name}.retrieved_contexts must be "
            "a list of non-empty strings."
        )

    return {
        "user_input": user_input,
        "retrieved_contexts": contexts,
        "response": response,
        "reference": reference,
    }


def build_ragas_datasets(
    paired_examples: Any,
) -> dict[str, list[dict[str, Any]]]:
    """Validate paired input and return one RAGAS sample list per system."""
    if not isinstance(paired_examples, list) or not paired_examples:
        raise ValueError("Input must be a non-empty JSON array of paired examples.")

    datasets = {system_name: [] for system_name in _SYSTEM_NAMES}
    for example_index, example in enumerate(paired_examples):
        if not isinstance(example, dict):
            raise ValueError(f"Example {example_index} must be a JSON object.")

        common = {
            "user_input": example.get("user_input"),
            "reference": example.get("reference"),
        }
        _validate_string(common["user_input"], "user_input", example_index)
        _validate_string(common["reference"], "reference", example_index)
        for system_name in _SYSTEM_NAMES:
            system_output = example.get(system_name)
            if not isinstance(system_output, dict):
                raise ValueError(
                    f"Example {example_index}: {system_name!r} must be an object."
                )
            system_sample = _validate_sample(
                {
                    **common,
                    "retrieved_contexts": system_output.get("retrieved_contexts"),
                    "response": system_output.get("response"),
                },
                system_name,
                example_index,
            )
            datasets[system_name].append(system_sample)
    return datasets


def load_paired_examples(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as input_file:
            return json.load(input_file)
    except FileNotFoundError as error:
        raise ValueError(f"Input JSON file does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Input is not valid JSON ({path}:{error.lineno}:{error.colno}): "
            f"{error.msg}"
        ) from error


def write_ragas_datasets(
    datasets: dict[str, list[dict[str, Any]]], output_dir: Path
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, Path] = {}
    for system_name in _SYSTEM_NAMES:
        output_path = output_dir / f"{system_name}_ragas.json"
        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump(datasets[system_name], output_file, ensure_ascii=False, indent=2)
            output_file.write("\n")
        output_paths[system_name] = output_path
    return output_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export paired Standard/Agentic outputs as separate RAGAS JSON files."
    )
    parser.add_argument(
        "input_json",
        type=Path,
        help="JSON array with shared user_input/reference and per-system outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ragas_data"),
        help="Directory for standard_ragas.json and agentic_ragas.json (default: ragas_data).",
    )
    args = parser.parse_args()

    datasets = build_ragas_datasets(load_paired_examples(args.input_json))
    output_paths = write_ragas_datasets(datasets, args.output_dir)
    for system_name, path in output_paths.items():
        print(f"Wrote {len(datasets[system_name])} {system_name} examples to {path}")


if __name__ == "__main__":
    main()
