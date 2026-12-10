import json

import pytest

from citygate.docs.parser import Block
from citygate.docs.retrieval_eval import (
    EvidenceNotFound,
    Question,
    QuestionFileError,
    evaluate_strategies,
    gold_pages,
    load_questions,
    render_results,
)

DOC = "gas-supply-plan"


def blocks() -> list[Block]:
    return [
        Block("text", 1, "Item 1", text="Acme builds widgets for industrial customers."),
        Block("text", 2, "Item 1A", text="Our supply chain depends on a single   supplier."),
        Block("table", 3, "Item 8", rows=[["Total net sales", "1,000"]]),
    ]


def question(text: str, evidence: str, document: str = DOC) -> Question:
    return Question(text, document, "answer", evidence)


def test_gold_pages_match_evidence_ignoring_case_and_spacing():
    assert gold_pages(blocks(), "supply chain depends on a single supplier") == {2}


def test_gold_pages_find_evidence_inside_a_table():
    assert gold_pages(blocks(), "Total net sales | 1,000") == {3}


def test_gold_pages_fail_when_the_evidence_is_missing():
    with pytest.raises(EvidenceNotFound):
        gold_pages(blocks(), "something the filing never says")


def test_recall_counts_a_hit_when_the_chunk_spans_the_gold_page():
    questions = [question("what does the supply chain depend on", "single supplier")]

    results, scored, problems = evaluate_strategies({DOC: blocks()}, questions)

    assert scored == 1 and problems == []
    assert results["section"] == {1: 1.0, 5: 1.0, 10: 1.0}
    assert results["fixed"][10] == 1.0


def test_recall_is_a_miss_when_the_answer_page_is_not_retrieved():
    filler = [Block("text", n, "Item 7", text=f"quarterly discussion {n}") for n in range(4, 30)]
    questions = [question("quarterly discussion", "single supplier")]

    results, _, _ = evaluate_strategies({DOC: [*blocks(), *filler]}, questions)

    assert results["section"][1] == 0.0


def test_questions_that_cannot_be_scored_are_listed_not_counted():
    questions = [
        question("supply chain", "single supplier"),
        question("anything", "text that is not there"),
        question("anything", "single supplier", document="other-filing"),
    ]

    _, scored, problems = evaluate_strategies({DOC: blocks()}, questions)

    assert scored == 1
    assert len(problems) == 2
    assert any("evidence not found" in p for p in problems)
    assert any("filing is not parsed" in p for p in problems)


def test_render_says_not_measured_without_questions():
    report = render_results({}, 0, [])

    assert "Not measured" in report
    assert "| fixed" not in report


def test_render_has_a_row_per_strategy():
    results = {"fixed": {1: 0.5, 5: 0.75, 10: 1.0}, "section": {1: 1.0, 5: 1.0, 10: 1.0}}

    report = render_results(results, 4, ["a problem"])

    assert "| fixed | 50.0% | 75.0% | 100.0% |" in report
    assert "| section | 100.0% | 100.0% | 100.0% |" in report
    assert "- a problem" in report








def test_blank_or_punctuation_only_evidence_is_never_found():
    for evidence in ("", "   ", "."):
        with pytest.raises(EvidenceNotFound):
            gold_pages(blocks(), evidence)


def test_evidence_copied_from_a_browser_table_matches():
    assert gold_pages(blocks(), "Total net sales\t1,000") == {3}
    assert gold_pages(blocks(), "total NET sales $1,000") == {3}


def test_zero_width_characters_in_evidence_are_ignored():
    assert gold_pages(blocks(), "single\u200b supplier") == {2}


def test_load_questions_reports_the_line_number_of_a_bad_line(tmp_path):
    path = tmp_path / "q.jsonl"
    good = json.dumps({"question": "q", "document": DOC, "answer": "a", "evidence": "e"})
    path.write_text(f"{good}\n{good}\nnot json\n")

    with pytest.raises(QuestionFileError, match=r"q\.jsonl:3: not valid JSON"):
        load_questions(path)


@pytest.mark.parametrize(
    "row, message",
    [
        ({"question": "q", "document": DOC, "answer": "a"}, "evidence"),
        ({"question": "q", "document": DOC, "answer": "a", "evidence": None}, "evidence"),
        ({"question": "q", "document": DOC, "answer": "a", "evidence": " "}, "evidence"),
        (["not", "an", "object"], "expected a JSON object"),
    ],
)
def test_load_questions_rejects_incomplete_rows(tmp_path, row, message):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps(row) + "\n")

    with pytest.raises(QuestionFileError, match=message):
        load_questions(path)


def test_load_questions_ignores_extra_keys_and_a_byte_order_mark(tmp_path):
    path = tmp_path / "q.jsonl"
    row = {"question": "q", "document": DOC, "answer": "a", "evidence": "e", "note": "x"}
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(row).encode() + b"\n")

    assert load_questions(path) == [Question("q", DOC, "a", "e")]






def test_load_questions_skips_blank_lines(tmp_path):
    path = tmp_path / "q.jsonl"
    row = {"question": "q", "document": DOC, "answer": "a", "evidence": "e"}
    path.write_text(json.dumps(row) + "\n\n")

    assert load_questions(path) == [Question("q", DOC, "a", "e")]
