"""Run the benchmark against an agent and report execution accuracy.

    uv run python -m citygate.agent.evaluate --out report.json

Execution accuracy compares the rows the agent's SQL returns with the rows the gold SQL returns, so two
different queries that answer the same question both count as right.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import expressions as exp

from citygate.agent.agent import Agent
from citygate.agent.answer import Status
from citygate.agent.benchmark import BenchmarkQuestion, load_questions, results_match
from citygate.agent.executor import run_query
from citygate.agent.failures import classify_failure
from citygate.agent.llm import LLMClient, OfflineLLM
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse

GOLD_ROW_CAP = 100_000


def evaluate(agent: Agent, warehouse: Warehouse, questions: list[BenchmarkQuestion], mode: str) -> dict[str, Any]:
    """Score every question the warehouse can answer; questions over tables it lacks are listed as skipped."""
    scored, skipped = [], []
    for question in questions:
        if _missing_tables(question.gold_sql, warehouse):
            skipped.append(question.id)
        else:
            scored.append(_score(agent, warehouse, question))
    return {"mode": mode, "skipped": skipped, "summary": summarise(scored), "per_question": scored}


def _missing_tables(sql: str, warehouse: Warehouse) -> list[str]:
    tree = sqlglot.parse_one(sql, read="duckdb")
    ctes = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    return [t.name for t in tree.find_all(exp.Table) if t.name not in ctes and not warehouse.has_table(t.name)]


def _score(agent: Agent, warehouse: Warehouse, question: BenchmarkQuestion) -> dict[str, Any]:
    started = time.perf_counter()
    # One user per question, so the rate limit never skews accuracy.
    answer = agent.ask(question.question, user_id=f"benchmark-{question.id}")
    latency = time.perf_counter() - started
    gold = run_query(warehouse, question.gold_sql, row_cap=GOLD_ROW_CAP)
    correct = answer.status is Status.ANSWERED and results_match(answer.rows, gold.rows, question.ordered)
    return {
        "id": question.id,
        "difficulty": question.difficulty,
        "question": question.question,
        "correct": correct,
        "status": str(answer.status),
        "predicted_sql": answer.sql,
        "gold_sql": question.gold_sql,
        "error": answer.error,
        "failure_class": None
        if correct
        else classify_failure(answer.status, answer.error, answer.sql, question.gold_sql),
        "attempts": answer.attempts,
        "latency_s": round(latency, 4),
    }


def summarise(per_question: list[dict[str, Any]]) -> dict[str, Any]:
    if not per_question:
        return {"questions": 0, "execution_accuracy": 0.0}
    by_difficulty: dict[str, list[bool]] = defaultdict(list)
    for row in per_question:
        by_difficulty[row["difficulty"]].append(row["correct"])
    latencies = [row["latency_s"] for row in per_question]
    return {
        "questions": len(per_question),
        "execution_accuracy": round(sum(r["correct"] for r in per_question) / len(per_question), 4),
        "by_difficulty": {d: round(sum(v) / len(v), 4) for d, v in sorted(by_difficulty.items())},
        "failure_classes": dict(Counter(r["failure_class"] for r in per_question if r["failure_class"])),
        "latency_p50_s": round(statistics.median(latencies), 4),
        "latency_max_s": max(latencies),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="warehouse file; defaults to the project warehouse")
    parser.add_argument("--live", action="store_true", help="use the Anthropic model instead of the offline matcher")
    parser.add_argument("--out", type=Path, help="write the JSON report here")
    args = parser.parse_args()

    questions = load_questions()
    llm: LLMClient
    if args.live:
        from citygate.agent.llm import AnthropicLLM

        llm = AnthropicLLM()
    else:
        llm = OfflineLLM(questions)
    with Warehouse(args.db or Settings.from_env().warehouse_path, read_only=True) as warehouse:
        report = evaluate(Agent(warehouse, llm), warehouse, questions, llm.mode)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    if report["skipped"]:
        print("skipped (tables missing):", ", ".join(report["skipped"]))


if __name__ == "__main__":
    main()
