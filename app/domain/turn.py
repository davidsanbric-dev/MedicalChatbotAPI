"""One turn of the agent: a visitor message and what was done about it."""

from dataclasses import dataclass, field

from app.domain.handoff import Handoff
from app.domain.passages import Passage


@dataclass(frozen=True)
class Source:
    """A condition page an answer drew on."""

    name: str
    url: str | None = None  # None if the page's address wasn't saved


@dataclass
class Turn:
    """One visitor message and what the agent did about it. The tools fill it in as they run;
    the answer, its sources and the handoff are then read from it."""

    session_id: str
    message: str
    answer: str = ""
    sources: list[Source] = field(default_factory=list)  # condition pages the answer drew on
    handoff: Handoff | None = None
    conditions: list[str] | None = None  # what list_conditions returned, if it ran

    @property
    def memory(self) -> str:
        """The answer as the conversation history keeps it: with the listed conditions, so a
        follow-up like "tell me about the first one" still knows what was shown."""
        if not self.conditions:  # list_conditions didn't run, or returned nothing
            return self.answer
        return f"{self.answer}\n\n{', '.join(self.conditions)}"

    def add_sources(self, passages: list[Passage]) -> None:
        """Remember the condition pages these passages came from, once each, in the order found."""
        for passage in passages:
            if passage.condition and all(source.name != passage.condition for source in self.sources):
                self.sources.append(Source(passage.condition, passage.url))
