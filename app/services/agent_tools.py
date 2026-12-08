"""The tools the agent's model may call (app/services/agent.py runs the loop around them).

Each tool is an AgentTools method: its docstring is the description the model reads, and its
args schema (SearchArgs, HandoffArgs) validates the arguments the model sends. What a tool
does is also recorded on the Turn, which the agent then reads its answer, sources and handoff from.
"""

import asyncio
import logging

from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from app.core.prompts import search_results
from app.domain import Handoff, Turn, Urgency
from app.repositories import HandoffRepository
from app.services import InsightsService, RetrievalService

logger = logging.getLogger(__name__)

LIST_CONDITIONS = "list_conditions"  # the tool whose result the frontend shows as a list


class SearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=300, description="A short search query in English.")


class HandoffArgs(BaseModel):
    reason: str = Field(min_length=3, max_length=500, description="Why a human is needed, in one sentence.")
    urgency: Urgency = Field(
        description='"emergency" for life-threatening signs, "urgent" for care needed today, else "routine".'
    )


class AgentTools:
    """The tools the model may call during one turn. Each tool is a method whose docstring is
    the description the model reads; what a tool does is also recorded on the turn."""

    def __init__(
        self,
        turn: Turn,
        retrieval_service: RetrievalService,
        insights_service: InsightsService,
        handoff_repository: HandoffRepository,
    ) -> None:
        self.turn = turn
        self.retrieval_service = retrieval_service
        self.insights_service = insights_service
        self.handoff_repository = handoff_repository
        self.for_model: list[BaseTool] = [
            StructuredTool.from_function(self.search_knowledge_base, args_schema=SearchArgs),
            StructuredTool.from_function(self.list_conditions),
            StructuredTool.from_function(self.request_human_handoff, args_schema=HandoffArgs),
        ]
        self._by_name = {tool.name: tool for tool in self.for_model}

    def search_knowledge_base(self, query: str) -> str:
        """Search the medical knowledge base for passages about symptoms, causes and treatments."""
        passages = self.retrieval_service.search(query)
        self.turn.add_sources(passages)
        return search_results(passages)

    def list_conditions(self) -> str:
        """Show the visitor the list of conditions the knowledge base covers."""
        self.turn.conditions = self.insights_service.condition_names()
        if not self.turn.conditions:  # nothing is shown to the visitor (see AgentService)
            return "The list of conditions is unavailable right now, so the visitor sees no list. Say so briefly."
        return (
            f"The visitor now sees these {len(self.turn.conditions)} conditions as a list under your answer, "
            f"so don't repeat them: {', '.join(self.turn.conditions)}."
        )

    def request_human_handoff(self, reason: str, urgency: Urgency) -> str:
        """Hand the conversation to a human from the care team."""
        handoff = Handoff(self.turn.session_id, Urgency(urgency), reason, self.turn.message)
        self.handoff_repository.add(handoff)
        self.turn.handoff = handoff
        return f"Handoff request #{handoff.reference} opened with urgency {handoff.urgency}. A person from the care team will follow up."

    async def run(self, call: ToolCall) -> ToolMessage:
        """Run one tool call and return its result as the tool message the model reads next."""
        return ToolMessage(await self._result_of(call), tool_call_id=call["id"], name=call["name"])

    async def _result_of(self, call: ToolCall) -> str:
        """The tool's text result; any failure goes back to the model as text it can react to."""
        tool = self._by_name.get(call["name"])
        if tool is None:
            return f"Error: there is no tool named {call['name']!r}."
        try:
            # Tools hit the database and the ONNX models: off the event loop, like the chat's retrieval.
            return await asyncio.to_thread(tool.invoke, call["args"])
        except Exception as error:  # noqa: BLE001 - any tool failure goes back to the model, not up the stack
            logger.warning("Tool %s failed: %s", call["name"], error)
            return f"Error: the tool {call['name']} failed ({type(error).__name__}). Try different arguments or answer without it."
