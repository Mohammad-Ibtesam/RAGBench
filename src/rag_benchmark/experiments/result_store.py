"""Result persistence and serialization utilities (Milestone 15 Contract).

Authoritative contract: AGENTS.md Section 6 (M15) and Section 10.
Writes one JSONL record per example/system, CSV summaries, and manifests.
Handles filesystem creation and atomic writes safely.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile
from typing import Any


def _atomic_write(path: Path, writer: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = Path(file.name)
            writer(file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _validate_unique_run_records(records: list[dict[str, Any]]) -> None:
    seen: set[tuple[str, str]] = set()
    for index, record in enumerate(records):
        example_id = record.get("example_id")
        system_name = record.get("system_name")
        if example_id is None or system_name is None:
            continue
        key = (str(example_id), str(system_name))
        if key in seen:
            raise ValueError(
                f"Duplicate result for example_id {key[0]!r}, "
                f"system_name {key[1]!r} at record {index}."
            )
        seen.add(key)


def write_jsonl(path: Path | str, records: list[dict[str, Any]]) -> None:
    """Write a list of dictionary records to a JSONL file.

    Args:
        path: Destination file path.
        records: List of dictionaries to serialize.
    """
    _validate_unique_run_records(records)
    file_path = Path(path)

    def write(file: Any) -> None:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    _atomic_write(file_path, write)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read records from a JSONL file into a list of dictionaries.

    Args:
        path: Source file path.

    Returns:
        List of deserialized dictionary records.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL file not found at: {file_path}")

    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line_str = line.strip()
            if not line_str:
                continue
            try:
                record = json.loads(line_str)
            except json.JSONDecodeError as err:
                raise ValueError(
                    f"Corrupt JSON on line {line_num} of {file_path}: {err}"
                ) from err
            if not isinstance(record, dict):
                raise ValueError(
                    f"JSONL record on line {line_num} of {file_path} must be an object."
                )
            records.append(record)
    return records


def write_csv(
    path: Path | str,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    """Write row dictionaries to a CSV file.

    Args:
        path: Destination CSV file path.
        rows: List of dictionary rows.
        fieldnames: Optional explicit column order. If None, derived from keys.
    """
    if not rows and fieldnames is None:
        return

    if fieldnames is None:
        # Preserve order of insertion across all rows
        seen = set()
        derived = []
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    derived.append(k)
        fieldnames = derived

    file_path = Path(path)

    def write(file: Any) -> None:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    _atomic_write(file_path, write)
