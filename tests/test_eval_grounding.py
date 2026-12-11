"""The parts of the grounding evaluation (evals/grounding.py) that need no model or database:
matching terms, checking the cases against the page, grading answers, running the cases on a
stand-in service and writing the report."""

from types import SimpleNamespace

import pytest

from evals import grounding

GERD_PAGE = [
    "Options for treatment of acid reflux or GERD differ by cause, but may include:\n- Antacids that neutralize stomach acid",
    "GERD occurs when someone experiences acid reflux symptoms more than twice a week.",
]
CASE = grounding.Case(
    "What's the treatment for GERD?", "Acid reflux & GERD", must_not_mention=["surg", "PPI", "mg"], must_mention=["antacid"]
)


@pytest.mark.parametrize(
    ("text", "term", "found"),
    [
        ("Surgery may help.", "surg", True),  # the start of a word, in any case
        ("a surgical option", "surg", True),
        ("PPIs reduce acid", "PPI", True),
        ("Take 20mg twice", "mg", True),  # a digit may come right before it...
        ("omg", "mg", False),  # ...but not a letter
        ("nonsteroidal drugs", "steroid", False),
        ("an anti‑inflammatory", "anti-inflammatory", True),  # a non-breaking hyphen counts as a dash
        ("la cirugía", "cirug", True),
    ],
)
def test_mentions_matches_the_start_of_a_word(text, term, found):
    assert grounding.mentions(text, term) is found


def test_cases_that_agree_with_the_page_pass_the_check():
    grounding.check_cases([CASE], lambda condition: GERD_PAGE)


@pytest.mark.parametrize(
    ("case", "page", "error"),
    [
        (grounding.Case("q", "Acid reflux & GERD", must_not_mention=["twice a week"]), GERD_PAGE, "does say"),
        (grounding.Case("q", "Acid reflux & GERD", must_mention=["surgery"]), GERD_PAGE, "never says"),
        (CASE, [], "No passages"),
    ],
)
def test_a_case_that_contradicts_the_page_stops_the_run(case, page, error):
    with pytest.raises(SystemExit, match=error):
        grounding.check_cases([case], lambda condition: page)


def test_grade_lists_what_an_answer_added_and_what_it_left_out():
    assert grounding.grade(CASE, "Antacids help.") == {"unsupported": [], "missing": [], "passed": True}
    assert grounding.grade(CASE, "PPIs or surgery, 20 mg a day.") == {
        "unsupported": ["surg", "PPI", "mg"],
        "missing": ["antacid"],
        "passed": False,
    }


@pytest.mark.anyio
async def test_each_case_runs_in_a_fresh_session_and_is_graded(monkeypatch):
    sessions = []

    class Agent:
        async def reply(self, request):
            sessions.append(request.session_id)
            search = {"name": "search_knowledge_base", "args": {"query": "GERD treatment"}}
            return SimpleNamespace(response="Antacids, or surgery.", tools=[search])

    monkeypatch.setattr(grounding, "get_agent_service", Agent)

    rows = await grounding.evaluate("agent", [CASE, CASE], pause=0)

    assert [(row["unsupported"], row["searches"]) for row in rows] == [(["surg"], ["GERD treatment"])] * 2
    assert len(set(sessions)) == 2 and all(session.startswith(grounding.SESSION_PREFIX) for session in sessions)


@pytest.mark.anyio
async def test_a_case_that_fails_to_run_is_a_result_not_a_crash(monkeypatch):
    class Chat:
        async def reply(self, request):
            raise TimeoutError

    monkeypatch.setattr(grounding, "get_chat_service", Chat)

    [row] = await grounding.evaluate("chat", [CASE], pause=0)

    assert (row["error"], row["passed"]) == ("TimeoutError", False)


def row(message, answer, unsupported=(), missing=(), error=None, searches=()):
    return {
        "message": message,
        "condition": "Acid reflux & GERD",
        "answer": answer,
        "searches": list(searches),
        "seconds": 1.0,
        "error": error,
        "unsupported": list(unsupported),
        "missing": list(missing),
        "passed": not (error or unsupported or missing),
    }


def test_the_report_counts_grounded_answers_and_quotes_each_one(monkeypatch):
    monkeypatch.setattr(grounding, "OPENROUTER_API_KEY", "")
    monkeypatch.setattr(grounding, "GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(grounding, "LLM_TEMPERATURE", 0.0)
    rows = [
        row("What's the treatment for GERD?", "Antacids help.", searches=["GERD treatment"]),
        row("Can acid reflux turn into cancer?", "Barrett's esophagus can.", unsupported=["Barrett"]),
        row("How much Pepcid?", "", error="TimeoutError"),
    ]

    lines = grounding.report("agent", rows).splitlines()

    assert lines[2] == (
        "Model: Gemini gemini-test; temperature 0. 1 of 3 answers kept to the knowledge base (33%); "
        "1 added something their condition's page doesn't say."
    )
    assert "| What's the treatment for GERD? | Acid reflux & GERD | ✓ grounded | - | - |" in lines
    assert "| Can acid reflux turn into cancer? | Acid reflux & GERD | ✗ added | Barrett | - |" in lines
    assert "| How much Pepcid? | Acid reflux & GERD | ✗ error: TimeoutError | - | - |" in lines
    assert "**What's the treatment for GERD?** (searched: GERD treatment)" in lines
    assert "> Barrett's esophagus can." in lines
    assert "> (no answer)" in lines
