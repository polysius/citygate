from pathlib import Path

from citygate.docs.parser import parse_filing
from citygate.docs.retrieval_eval import evaluate_strategies, load_questions, render_results
from citygate.docs.synth import generate

QUESTIONS = Path(__file__).with_name("questions.jsonl")
MIN_RECALL_AT_5 = 0.8


def test_bm25_over_the_synthetic_filings_reaches_recall_at_5(settings, capsys):
    generate(settings)
    files = settings.synthetic_dir / "docs" / "files"
    documents = {p.stem: parse_filing(p.read_bytes()).blocks for p in sorted(files.glob("*.html"))}
    questions = load_questions(QUESTIONS)

    results, scored, problems = evaluate_strategies(documents, questions)

    with capsys.disabled():
        print("\n" + render_results(results, scored, problems))
    assert problems == []
    assert scored == len(questions) >= 12
    assert results["section"][5] >= MIN_RECALL_AT_5
