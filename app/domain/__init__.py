"""The rules of the service, in plain Python: what a passage is and when it is relevant,
how urgent a visitor's situation is, what a handoff to a human holds, and what one
turn of the agent records.

Nothing here does I/O or imports SQLAlchemy, LangChain or another `app` package, so the
rules can be read and tested on their own. Services orchestrate them; repositories store them.

Other packages import these names from `app.domain`.
"""

from app.domain.handoff import Handoff, Urgency
from app.domain.passages import RELEVANCE_THRESHOLD, TOP_N, Passage, select_relevant
from app.domain.symptoms import most_shared
from app.domain.triage import emergency_advice, is_emergency
from app.domain.turn import Source, Turn

__all__ = [
    "RELEVANCE_THRESHOLD",
    "TOP_N",
    "Handoff",
    "Passage",
    "Source",
    "Turn",
    "Urgency",
    "emergency_advice",
    "is_emergency",
    "most_shared",
    "select_relevant",
]
