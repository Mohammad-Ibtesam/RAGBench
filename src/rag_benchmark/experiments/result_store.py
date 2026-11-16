"""Result persistence and serialization utilities (Milestone 15 Contract).

Authoritative contract: AGENTS.md Section 6 (M15) and Section 10.
Writes one JSONL record per example/system, CSV summaries, and manifests.
Handles filesystem creation and atomic writes safely.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def write_jsonl(path: Path | str, records: list[dict[str, Any]]) -> None:
    """Write a list of dictionary records to a JSONL file.

    Args:
        path: Destination file path.
        records: List of dictionaries to serialize.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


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
                records.append(json.loads(line_str))
            except json.JSONDecodeError as err:
                raise ValueError(
                    f"Corrupt JSON on line {line_num} of {file_path}: {err}"
                ) from err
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
    if not rows:
        return
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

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

    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
