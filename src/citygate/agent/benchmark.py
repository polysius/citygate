"""Benchmark questions with gold SQL, and the execution-accuracy comparison of two result sets."""

from __future__ import annotations

import datetime
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

BENCHMARK_PATH = Path(__file__).with_name("benchmark.yaml")


@dataclass(frozen=True)
class BenchmarkQuestion:
    id: str
    difficulty: str  # easy | medium | hard
    question: str
    gold_sql: str
    ordered: bool = False  # true when the row order is part of the answer


def load_questions(path: Path = BENCHMARK_PATH) -> list[BenchmarkQuestion]:
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        BenchmarkQuestion(
            id=entry["id"],
            difficulty=entry["difficulty"],
            question=entry["question"],
            gold_sql=" ".join(entry["gold_sql"].split()),
            ordered=entry.get("ordered", False),
        )
        for entry in entries
    ]


def _canonical(value: Any) -> Any:
    if isinstance(value, (Decimal, float)):
        return round(float(value), 2)
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return value


def results_match(predicted: Sequence[Sequence[Any]], gold: Sequence[Sequence[Any]], ordered: bool = False) -> bool:
    """Execution accuracy: same rows, ignoring row order unless the question asks for an order."""
    predicted_rows = [tuple(_canonical(v) for v in row) for row in predicted]
    gold_rows = [tuple(_canonical(v) for v in row) for row in gold]
    if ordered:
        return predicted_rows == gold_rows
    return Counter(predicted_rows) == Counter(gold_rows)
