"""Unit tests for result persistence (JSONL and CSV writers)."""

from __future__ import annotations

import csv
from pathlib import Path
import pytest

from rag_benchmark.experiments.result_store import read_jsonl, write_csv, write_jsonl


@pytest.mark.unit
def test_jsonl_round_trip(tmp_path: Path) -> None:
    test_file = tmp_path / "test_records.jsonl"
    records = [
        {"example_id": "e1", "answer": "yes", "score": 1.0},
        {"example_id": "e2", "answer": "no", "score": 0.5},
    ]

    write_jsonl(test_file, records)
    loaded = read_jsonl(test_file)
    assert len(loaded) == 2
    assert loaded[0]["example_id"] == "e1"
    assert loaded[1]["score"] == 0.5


@pytest.mark.unit
def test_jsonl_corrupt_file_raises_value_error(tmp_path: Path) -> None:
    corrupt_file = tmp_path / "corrupt.jsonl"
    corrupt_file.write_text('{"valid": 1}\n{not valid json\n')

    with pytest.raises(ValueError, match="Corrupt JSON on line 2"):
        read_jsonl(corrupt_file)


@pytest.mark.unit
def test_csv_writing(tmp_path: Path) -> None:
    csv_file = tmp_path / "summary.csv"
    rows = [
        {"system": "standard", "em": 0.65, "f1": 0.72},
        {"system": "agentic", "em": 0.78, "f1": 0.84},
    ]

    write_csv(csv_file, rows)
    assert csv_file.exists()

    with open(csv_file, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 2
        assert reader[0]["system"] == "standard"
        assert float(reader[1]["em"]) == 0.78
