"""The parts of the retrieval evaluation (evals/retrieval.py) that need no database or
models: loading the cases, scoring each stage, the threshold sweep and the report."""

import pytest

from app.domain import RELEVANCE_THRESHOLD, Passage
from evals.retrieval import Case, evaluate, load_cases, report, sweep

ABOVE = RELEVANCE_THRESHOLD + 0.5  # relevant at the production threshold
BELOW = RELEVANCE_THRESHOLD - 2.0  # not relevant, but kept by a threshold 3 lower

CASES = [
    Case("How is acne treated?", "Acne"),
    Case("What helps asthma?", "Asthma"),
    Case("Who won the cup?", None),
]
RANKED = [  # each question's candidates, in cross-encoder order
    [Passage("acne 1", 0.8, ABOVE + 4, "Acne"), Passage("rash 1", 0.9, ABOVE, "Rash")],
    [Passage("asthma 1", 0.7, BELOW, "Asthma")],
    [Passage("acne 2", 0.6, ABOVE, "Acne")],
]
TOTALS = {"Acne": 4, "Asthma": 2, "Rash": 3}  # passages per condition in the knowledge base


def test_load_cases_skips_blank_lines(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"question": "What is acne?", "condition": "Acne"}\n\n{"question": "Hi", "condition": null}\n')

    assert load_cases(path) == [Case("What is acne?", "Acne"), Case("Hi", None)]


def test_evaluate_scores_the_pipeline_and_lists_misses_and_leaks():
    result = evaluate(CASES, RANKED, TOTALS, k=2)

    assert (result["on_topic"], result["off_topic"]) == (2, 1)
    pipeline = result["summary"]["pipeline"]
    assert pipeline["hit_rate"] == 0.5  # acne found, asthma not
    assert pipeline["precision"] == 0.25  # acne 1 of 2 right, asthma nothing returned
    assert pipeline["empty_on_topic"] == 0.5
    assert pipeline["abstained_off_topic"] == 0.0
    assert result["misses"] == [
        {"question": "What helps asthma?", "expected": "Asthma", "got": ["(nothing above the threshold)"]}
    ]
    assert result["leaks"] == [{"question": "Who won the cup?", "got": ["Acne"]}]
    assert [o["outcome"] for o in result["outcomes"]] == ["found", "none", "leak"]


def test_evaluate_stops_on_a_condition_missing_from_the_knowledge_base():
    with pytest.raises(SystemExit, match="Unknown condition"):
        evaluate([Case("What is gout?", "Gout")], [[]], TOTALS, k=2)


def test_sweep_needs_one_ranking_per_case():
    with pytest.raises(ValueError):
        sweep(CASES, RANKED[:2], [RELEVANCE_THRESHOLD])


def test_sweep_trades_answered_questions_for_silence_on_off_topic_ones():
    low, current, high = sweep(CASES, RANKED, [RELEVANCE_THRESHOLD - 3, RELEVANCE_THRESHOLD, RELEVANCE_THRESHOLD + 10])

    assert (low["hit_rate"], low["abstained_off_topic"]) == (1.0, 0.0)
    assert (current["hit_rate"], current["abstained_off_topic"]) == (0.5, 0.0)
    assert (high["hit_rate"], high["empty_on_topic"], high["abstained_off_topic"]) == (0.0, 1.0, 1.0)


def test_the_report_marks_the_current_threshold_and_lists_misses_and_leaks():
    result = evaluate(CASES, RANKED, TOTALS, k=2) | {"documents": 9, "processor": "v6"}
    rows = sweep(CASES, RANKED, [RELEVANCE_THRESHOLD - 1, RELEVANCE_THRESHOLD])

    text = report(result, rows)

    assert "Knowledge base: 9 passages from worker v6." in text
    assert "at most 2 of its 2-4 passages" in text  # from TOTALS, not a fixed range
    assert text.count("(current)") == 1
    assert f"| {RELEVANCE_THRESHOLD:g} (current) |" in text
    assert "## Pipeline misses (1)" in text
    assert "| What helps asthma? | Asthma | (nothing above the threshold) |" in text
    assert "- Who won the cup? → Acne" in text
