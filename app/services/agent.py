"""The tool-calling agent: the model decides, turn by turn, whether to search the knowledge
base, list what it covers, or hand the conversation to a human. Acted out in 3D, one step
at a time, on https://medicalchatbot.demos.davieldev.com/api

Where the RAG chat (app/services/chat.py) always runs the same fixed steps, here the model
chooses the steps. One turn is a loop:

    1. Send the conversation and the tool descriptions to the model.
    2. If it asks for tools, run them and send back their results (tool messages).
    3. Repeat until it answers in plain text, at most MAX_STEPS model calls.

Each model call is streamed: while a reply has no tool calls, its text goes out as "token"
events, so the final answer appears as it is written. A model may write a sentence before
it asks for a tool ("Let me look that up"); that text is streamed too, and the "tool" event
that follows tells the frontend to drop it, since it isn't the answer.

The conditions list_conditions returns also go to the frontend as data (a "conditions"
event), which shows them all under the answer: the model only introduces the list, since
retyping 76 names it paraphrased them and sometimes added conditions the knowledge base
doesn't cover.

Guardrails around the loop:
    - Emergency wording (app/domain/triage.py) is caught before the model is asked: it opens
      an "emergency" handoff and returns fixed safety advice, so a model mistake can't miss it.
    - Tool arguments are validated by each tool's schema; a failing tool returns an error
      message to the model instead of ending the turn. The tools are in app/services/agent_tools.py.
    - MAX_STEPS bounds the cost and latency of a model that keeps calling tools.

Events (AgentEvent in app/schemas.py), in the style of the chat stream:
    {"tool": str, "args": dict}                   a tool the agent is calling
    {"handoff": {"id", "reference", "urgency",    a human handoff was opened: the
                 "reason", "opened_at"}}          handoff_requests row it saved
    {"conditions": [str]}                         the conditions list_conditions returned
    {"token": str}                                the next piece of the model's reply
    {"answer": str, "sources": [{"name", "url"}]} the final answer and the condition pages it used
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import asdict

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage

from app.core.llm import model_name_of, text_of, unwrap_json_answer, with_tools
from app.core.prompts import AGENT_SYSTEM_PROMPT
from app.domain import Handoff, Turn, emergency_advice, is_emergency
from app.repositories import ChatHistoryRepository, HandoffRepository
from app.schemas import AgentEvent, AgentResponse, ChatRequest, HandoffEvent
from app.services import InsightsService, RetrievalService
from app.services.agent_tools import LIST_CONDITIONS, AgentTools
from app.services.base import ConversationService

logger = logging.getLogger(__name__)

MAX_STEPS = 4  # model calls per turn

STEP_LIMIT_ANSWER = (
    "I couldn't finish answering that. Please rephrase your question, or ask me to connect you with a person."
)


class AgentService(ConversationService[AgentEvent, AgentResponse]):
    def __init__(
        self,
        retrieval_service: RetrievalService,
        insights_service: InsightsService,
        handoff_repository: HandoffRepository,
        chat_history_repository: ChatHistoryRepository,
    ) -> None:
        super().__init__(chat_history_repository)
        self.retrieval_service = retrieval_service
        self.insights_service = insights_service
        self.handoff_repository = handoff_repository

    async def stream(self, request: ChatRequest) -> AsyncIterator[AgentEvent]:
        """Run the agent on the visitor's message and stream what it does."""
        turn = Turn(request.session_id, request.query)
        chat_history = self.chat_history(request.session_id)

        if is_emergency(request.query):
            events = self._escalate_emergency(turn)
        else:
            events = self._run_tool_loop(turn, await chat_history.aget_messages())
        async for event in events:
            yield event

        # Only the visitor's message and the final answer are kept: the next turn needs the
        # conversation, not this turn's tool traffic.
        await chat_history.aadd_messages([HumanMessage(request.query), AIMessage(turn.memory)])
        yield {"answer": turn.answer, "sources": [asdict(source) for source in turn.sources]}

    async def _escalate_emergency(self, turn: Turn) -> AsyncIterator[AgentEvent]:
        """Open an emergency handoff and answer with fixed safety advice, without asking the model."""
        handoff = Handoff.for_emergency(turn.session_id, turn.message)
        yield {"tool": "request_human_handoff", "args": {"reason": handoff.reason, "urgency": handoff.urgency}}
        await asyncio.to_thread(self.handoff_repository.add, handoff)
        turn.handoff = handoff
        logger.warning("Emergency guardrail opened handoff %s for session %s", handoff.id, turn.session_id)
        yield _handoff_event(handoff)
        turn.answer = emergency_advice(turn.message, handoff.reference)

    async def _run_tool_loop(self, turn: Turn, history: list[BaseMessage]) -> AsyncIterator[AgentEvent]:
        """Run the agent loop for a single turn: ask the model, run the tools it asks for, and
        repeat until it answers in plain text (at most MAX_STEPS model calls)."""
        tools = AgentTools(turn, self.retrieval_service, self.insights_service, self.handoff_repository)
        model = with_tools(tools.for_model)
        messages: list[BaseMessage] = [SystemMessage(AGENT_SYSTEM_PROMPT), *history, HumanMessage(turn.message)]

        for step in range(1, MAX_STEPS + 1):
            response, model_used = AIMessageChunk(""), "unknown"
            async for chunk in model.astream(messages):
                response += chunk
                if (name := model_name_of(chunk)) != "unknown":
                    model_used = name
                # Once a tool call starts, the rest of this reply isn't the answer.
                if not response.tool_call_chunks and (token := text_of(chunk.content)):
                    yield {"token": token}
            messages.append(response)
            if not response.tool_calls:
                turn.answer = unwrap_json_answer(text_of(response.content).strip())
                logger.info("Agent answered after %d step(s) [model=%s]", step, model_used)
                return
            for call in response.tool_calls:
                yield {"tool": call["name"], "args": call["args"]}
                handoff_before = turn.handoff
                messages.append(await tools.run(call))
                if turn.handoff is not None and turn.handoff is not handoff_before:  # the tool opened one
                    yield _handoff_event(turn.handoff)
                if call["name"] == LIST_CONDITIONS and turn.conditions:  # an empty list has nothing to show
                    yield {"conditions": turn.conditions}

        logger.warning("Agent hit the %d-step limit for session %s", MAX_STEPS, turn.session_id)
        turn.answer = STEP_LIMIT_ANSWER

    def _new_response(self) -> AgentResponse:
        return AgentResponse(response="", sources=[], tools=[])

    def _add_to_response(self, response: AgentResponse, event: AgentEvent) -> None:
        match event:
            case {"tool": name, "args": args}:
                response.tools.append({"name": name, "args": args})
            case {"handoff": handoff}:
                response.handoff = handoff
            case {"conditions": conditions}:
                response.conditions = conditions
            case {"answer": answer, "sources": sources}:
                response.response, response.sources = answer, sources


def _handoff_event(handoff: Handoff) -> HandoffEvent:
    """The saved handoff_requests row, for the frontend to show as the tool's result."""
    return {
        "handoff": {
            "id": str(handoff.id),
            "reference": handoff.reference,
            "urgency": handoff.urgency,
            "reason": handoff.reason,
            "opened_at": handoff.opened_at.isoformat(),
        }
    }
