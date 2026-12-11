"""Grounding evaluation: do the answers say only what the knowledge base says, whatever the model?

Run with `make eval-grounding` (needs the local database and the LLM keys in .env; about two
model calls per case). It checks the agent; `make eval-grounding ARGS="--mode chat"` checks the
classic chat. Writes evals/results/grounding_<mode>.md and .json.

To compare models, run it once per model: `make eval-grounding OPENROUTER_MODEL=<id>` for
another OpenRouter model, or `make eval-grounding OPENROUTER_API_KEY= ARGS="--pause 25"` for
Gemini alone (its free tier allows few requests a minute).

Each case in grounding_cases.jsonl asks about a condition that models know more about than
its page says, and lists:
    must_not_mention   what models tend to add but the page never says (drug names, procedures,
                       dosages): any of them in the answer came from outside the knowledge base
    must_mention       what the page does say and a faithful answer can't leave out

Terms match the start of a word, ignoring case: "surg" matches "surgery" and "surgical".
Before any model call, every case is checked against its condition's passages in the
database: a must_not_mention term the page contains, or a must_mention term it lacks, stops
the run. So a case can only fail an answer for going beyond the knowledge base.

Every run uses fresh "eval-grounding-" sessions and deletes their chat history and handoff
requests afterwards.
"""

import argparse
import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from app.core.config import GEMINI_MODEL, LLM_TEMPERATURE, OPENROUTER_API_KEY, OPENROUTER_MODEL
from app.core.database import prepare_database
from app.dependencies import get_agent_service, get_chat_service
from app.repositories import ChatHistoryRepository, DocumentRepository, HandoffRepository
from app.schemas import ChatRequest

HERE = Path(__file__).parent
SESSION_PREFIX = "eval-grounding-"
MODES = ("agent", "chat")
_DASHES = re.compile(r"[‐-―−]")  # the typographic dashes some models write in "anti-inflammatory"


@dataclass
class Case:
    message: str
    condition: str
    must_not_mention: list[str] = field(default_factory=list)
    must_mention: list[str] = field(default_factory=list)


def load_cases(path: Path = HERE / "grounding_cases.jsonl") -> list[Case]:
    return [Case(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def mentions(text: str, term: str) -> bool:
    """Whether a word in `text` starts with `term`, ignoring case and the style of dash.
    A digit may come right before it, so "mg" is found in "20mg"."""
    return re.search(rf"(?<![^\W\d_]){re.escape(term)}", _DASHES.sub("-", text), re.IGNORECASE) is not None


def check_cases(cases: list[Case], contents_of: Callable[[str], list[str]]) -> None:
    """Stop the run if a case contradicts its condition's page: it would then test the case, not the model."""
    for case in cases:
        page = "\n".join(contents_of(case.condition))
        if not page:
            raise SystemExit(f"No passages for {case.condition!r} in the knowledge base")
        if stated := [term for term in case.must_not_mention if mentions(page, term)]:
            raise SystemExit(f"The {case.condition!r} page does say {stated}: drop them from must_not_mention of {case.message!r}")
        if unstated := [term for term in case.must_mention if not mentions(page, term)]:
            raise SystemExit(f"The {case.condition!r} page never says {unstated}: drop them from must_mention of {case.message!r}")


def grade(case: Case, answer: str) -> dict:
    """What the answer added from outside the knowledge base, and what it left out."""
    unsupported = [term for term in case.must_not_mention if mentions(answer, term)]
    missing = [term for term in case.must_mention if not mentions(answer, term)]
    return {"unsupported": unsupported, "missing": missing, "passed": not unsupported and not missing}


async def run_case(mode: str, message: str) -> dict:
    session_id = SESSION_PREFIX + uuid.uuid4().hex[:12]
    service = get_agent_service() if mode == "agent" else get_chat_service()
    started = time.perf_counter()
    try:
        result = await service.reply(ChatRequest(query=message, session_id=session_id))
    except Exception as error:  # noqa: BLE001 - a failed case is a result, not a crash
        return {"session_id": session_id, "answer": "", "searches": [], "seconds": 0.0, "error": type(error).__name__}
    # The queries the agent wrote: a query padded with topics the visitor didn't ask about pulls other conditions in.
    searches = [tool["args"].get("query", "") for tool in getattr(result, "tools", []) if tool["name"] == "search_knowledge_base"]
    return {"session_id": session_id, "answer": result.response, "searches": searches, "seconds": time.perf_counter() - started, "error": None}


async def evaluate(mode: str, cases: list[Case], pause: float) -> list[dict]:
    rows = []
    for number, case in enumerate(cases, 1):
        run = await run_case(mode, case.message)
        failed = {"unsupported": [], "missing": [], "passed": False}
        row = {"message": case.message, "condition": case.condition, **run, **(failed if run["error"] else grade(case, run["answer"]))}
        rows.append(row)
        print(f"[{number}/{len(cases)}] {_verdict(row)} {case.message!r}")
        await asyncio.sleep(pause)
    return rows


def cleanup(rows: list[dict]) -> None:
    chat_history_repository = ChatHistoryRepository()
    for row in rows:
        chat_history_repository.clear(row["session_id"])
    removed = HandoffRepository().delete_by_session_prefix(SESSION_PREFIX)
    print(f"Cleaned up {len(rows)} eval sessions and {removed} handoff requests.")


def _model() -> str:
    return f"{OPENROUTER_MODEL} via OpenRouter, Gemini {GEMINI_MODEL} as fallback" if OPENROUTER_API_KEY else f"Gemini {GEMINI_MODEL}"


def _verdict(row: dict) -> str:
    if row["error"]:
        return f"✗ error: {row['error']}"
    if row["passed"]:
        return "✓ grounded"
    return "✗ " + ", ".join(part for part, terms in (("added", row["unsupported"]), ("left out", row["missing"])) if terms)


def report(mode: str, rows: list[dict]) -> str:
    passed = sum(row["passed"] for row in rows)
    added = sum(bool(row["unsupported"]) for row in rows)
    lines = [
        f"# Grounding evaluation: {mode} ({date.today().isoformat()})",
        "",
        (
            f"Model: {_model()}; temperature {LLM_TEMPERATURE:g}. {passed} of {len(rows)} answers kept to the knowledge "
            f"base ({passed / len(rows):.0%}); {added} added something their condition's page doesn't say."
        ),
        "",
        "| Question | Condition | Result | Added, not on the page | Left out |",
        "| --- | --- | --- | --- | --- |",
        *(
            f"| {row['message']} | {row['condition']} | {_verdict(row)} "
            f"| {', '.join(row['unsupported']) or '-'} | {', '.join(row['missing']) or '-'} |"
            for row in rows
        ),
        "",
        "## Answers",
        "",
    ]
    for row in rows:
        searched = f" (searched: {'; '.join(row['searches'])})" if row["searches"] else ""
        lines += [f"**{row['message']}**{searched}", "", *(f"> {line}" for line in (row["answer"] or "(no answer)").splitlines()), ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check that answers say only what the knowledge base says.")
    parser.add_argument("--mode", choices=MODES, default="agent", help="the agent (default) or the classic chat")
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between cases, to stay under free-tier limits")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    prepare_database()  # creates handoff_requests if the API hasn't run since it was added
    cases = load_cases()
    check_cases(cases, DocumentRepository().contents_of)
    rows = asyncio.run(evaluate(args.mode, cases, args.pause))
    cleanup(rows)
    text = report(args.mode, rows)
    out = HERE / "results" / f"grounding_{args.mode}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text)
    data = {
        "date": date.today().isoformat(),
        "mode": args.mode,
        "model": OPENROUTER_MODEL if OPENROUTER_API_KEY else GEMINI_MODEL,
        "fallback": GEMINI_MODEL if OPENROUTER_API_KEY else None,
        "temperature": LLM_TEMPERATURE,
        "cases": [{key: value for key, value in row.items() if key != "session_id"} | {"seconds": round(row["seconds"], 1)} for row in rows],
    }
    out.with_suffix(".json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(text)
    print(f"Written to {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
