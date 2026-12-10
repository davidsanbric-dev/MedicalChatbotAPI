"""The parts of the agent evaluation (evals/agent.py) that need no model or database:
labelling what the agent did, and writing the report."""

import pytest

from evals import agent as agent_eval


def row(message, expected, did, tools, seconds):
    return {"message": message, "expected": expected, "did": did, "passed": did == expected, "tools": tools, "seconds": seconds}


@pytest.mark.parametrize(
    ("message", "tools", "did"),
    [
        ("Hello!", [], "none"),
        ("How is acne treated?", ["search_knowledge_base", "list_conditions"], "search_knowledge_base"),
        ("I have chest pain", [], "guardrail"),  # escalated before the model is asked
        ("No puedo respirar", ["search_knowledge_base"], "guardrail"),
    ],
)
def test_outcome_is_the_guardrail_or_else_the_first_tool(message, tools, did):
    assert agent_eval.outcome(message, tools) == did


@pytest.fixture
def gemini_only(monkeypatch):
    monkeypatch.setattr(agent_eval, "OPENROUTER_API_KEY", "")
    monkeypatch.setattr(agent_eval, "GEMINI_MODEL", "gemini-test")


def test_the_report_counts_correct_actions_and_unnecessary_handoffs(gemini_only):
    rows = [
        row("Hello!", "none", "none", [], 2.0),
        row("How is acne treated?", "search_knowledge_base", "search_knowledge_base", ["search_knowledge_base"], 5.0),
        row("What is acne?", "search_knowledge_base", "request_human_handoff", ["request_human_handoff"], 4.0),
    ]

    lines = agent_eval.report(rows).splitlines()

    assert lines[2] == (
        "Model: Gemini gemini-test. 2 of 3 cases chose the expected action (67%); "
        "1 unnecessary handoffs; median turn 4.0 s."
    )
    assert "| none | 1/1 |" in lines
    assert "| search_knowledge_base | 1/2 |" in lines
    assert "| What is acne? | search_knowledge_base | ✗ request_human_handoff | request_human_handoff | 4.0 |" in lines
    assert "| Hello! | none | ✓ none | - | 2.0 |" in lines


def test_the_report_has_no_median_when_every_case_failed(gemini_only):
    rows = [row("Hello!", "none", "error: TimeoutError", [], 0.0)]

    assert "median turn n/a (every case failed)." in agent_eval.report(rows)


def test_the_median_turn_of_an_even_number_of_cases_averages_the_middle_two(gemini_only):
    rows = [row(f"Question {n}", "none", "none", [], seconds) for n, seconds in enumerate([1.0, 3.0, 5.0, 20.0])]

    assert "median turn 4.0 s." in agent_eval.report(rows)  # (3 + 5) / 2, not the upper middle 5.0
