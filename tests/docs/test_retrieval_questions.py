"""The search the product runs must find the passage that answers each hand-labelled question.

`questions.jsonl` holds one question per line, with the filing it is about and a sentence or table
row copied from that filing as evidence.
"""

import json
import re
from pathlib import Path

from citygate.docs.search import cited_search

QUESTIONS = Path(__file__).with_name("questions.jsonl")
TOP_K = 5
MIN_RECALL = 0.8


def words(text: str) -> str:
    """Lowercase words only, so evidence matches a table row joined with " | "."""
    return " ".join(re.findall(r"\w+", text.lower()))


def test_cited_search_finds_the_evidence_in_the_top_hits(filed_index):
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]

    missed = [
        row["question"]
        for row in rows
        if not any(
            hit.citation.doc_id == row["document"] and words(row["evidence"]) in words(hit.text)
            for hit in cited_search(filed_index, row["question"], k=TOP_K)
        )
    ]

    assert len(rows) >= 12
    assert 1 - len(missed) / len(rows) >= MIN_RECALL, missed
