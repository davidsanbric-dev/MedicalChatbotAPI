"""One chat turn: understand the question, find passages, stream the answer.

These are the classic chat's four steps, on https://medicalchatbot.demos.davieldev.com/api#classic. The events
(ChatEvent in app/schemas.py) are what the chat shows while it waits
(https://medicalchatbot.demos.davieldev.com/interface#streaming):
    {"stage": "rephrasing"}             understanding the question
    {"stage": "retrieving"}             searching the knowledge base
    {"stage": "found", "count": int}    passages selected as context
    {"token": str}                      the next piece of the answer
    {"answer": str}                     the final answer
"""

import asyncio
import logging
from collections.abc import AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage

from app.core.llm import llm, model_name_of, text_of, unwrap_json_answer
from app.core.prompts import ANSWER_PROMPT, REPHRASE_PROMPT, answer_context
from app.domain import Passage
from app.repositories import ChatHistoryRepository
from app.schemas import ChatEvent, ChatRequest, ChatResponse
from app.services import RetrievalService
from app.services.base import ConversationService

logger = logging.getLogger(__name__)


class ChatService(ConversationService[ChatEvent, ChatResponse]):
    def __init__(self, retrieval_service: RetrievalService, chat_history_repository: ChatHistoryRepository) -> None:
        super().__init__(chat_history_repository)
        self.retrieval_service = retrieval_service
        self._rephrase_chain = REPHRASE_PROMPT | llm
        self._answer_chain = ANSWER_PROMPT | llm

    async def stream(self, request: ChatRequest) -> AsyncIterator[ChatEvent]:
        yield {"stage": "rephrasing"}
        question = await self._rephrase(request)

        yield {"stage": "retrieving"}
        passages = await self._search(question)
        yield {"stage": "found", "count": len(passages)}

        async for event in self._stream_answer(request, answer_context(passages)):
            yield event

    async def _rephrase(self, request: ChatRequest) -> str:
        """The question as a standalone search query, in English like the knowledge base."""
        history = await self.chat_history(request.session_id).aget_messages()
        response = await self._rephrase_chain.ainvoke({"conversation_history": history, "input": request.query})
        # Models sometimes wrap the query in quotes, which would pollute the embedding.
        question = text_of(response.content).strip().strip("\"'").strip()
        logger.info("Rephrased [model=%s]: %r -> %r", model_name_of(response), request.query, question)
        return question

    async def _search(self, question: str) -> list[Passage]:
        # Embedding, SQL and re-ranking block; in a worker thread they can't stall other visitors' streams.
        passages = await asyncio.to_thread(self.retrieval_service.search, question)
        if not passages:
            logger.warning("No relevant passages for %r", question)
        return passages

    async def _stream_answer(self, request: ChatRequest, context: str) -> AsyncIterator[ChatEvent]:
        """The answer token by token, then whole; saving the turn to the session's history."""
        chat_history = self.chat_history(request.session_id)
        history = await chat_history.aget_messages()
        parts: list[str] = []
        model = "unknown"
        async for chunk in self._answer_chain.astream(
            {"conversation_history": history, "input": request.query, "context": context}
        ):
            if (name := model_name_of(chunk)) != "unknown":
                model = name
            if token := text_of(chunk.content):
                parts.append(token)
                yield {"token": token}
        logger.info("Answer generated [model=%s]", model)
        # Saved as shown, like the agent's answers, so a JSON wrapper never reaches the history
        # the next turn reads. Only once the answer is complete: a stream that fails or is
        # stopped leaves the history as it was.
        answer = unwrap_json_answer("".join(parts).strip())
        await chat_history.aadd_messages([HumanMessage(request.query), AIMessage(answer)])
        yield {"answer": answer}

    def _new_response(self) -> ChatResponse:
        return ChatResponse(response="")

    def _add_to_response(self, response: ChatResponse, event: ChatEvent) -> None:
        if "answer" in event:
            response.response = event["answer"]
